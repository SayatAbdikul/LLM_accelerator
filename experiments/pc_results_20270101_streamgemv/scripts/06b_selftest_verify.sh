#!/bin/bash
# Second half of the self-test on the small synthetic model: the independent verification of the records made by
# 06_selftest_tiny.sh, then the four negative controls described there and a fifth (the
# baseline's runs presented under the streaming plan).  (The first run of the self-test stopped at
# this verification: two checks of the verifier itself were wrong for programs with array attention -- WBUF is also
# written by buffer copies of the keys, and the stock program has no vector dispatch.  The verifier was corrected;
# the records were not made again.)
set -euo pipefail
source "$(dirname "$0")/env.sh"
W="$SCRATCH/tinytest"; W4="$SCRATCH/tinytest_i4"; test -d "$W/steps" && test -d "$W4/steps"
rm -rf "$W/verify" "$W/negative_outputs" "$W/negative_baseline_as_stream" "$W/negative_counter" "$W/negative_interval" "$W/negative_baseline_runs_under_stream_plan"
sum=$(sha256sum "$RUNNER" | cut -d' ' -f1)
"$PYTHON" -I -B "$VERIFY" --work "$W" --work-i4 "$W4" --out "$W/verify" --runner-sha256 "$sum"
echo "verify exit $?"
copy() { mkdir "$1" "$1/i4"; cp -r "$W/plan" "$W/steps" "$W/attempts" "$W/observed" "$W/ref_b1" "$1/"; cp -r "$W4/steps" "$W4/attempts" "$W4/observed" "$1/i4/"; }
# 1. changed outputs
N="$W/negative_outputs"; copy "$N"
"$PYTHON" -I -B - "$N" <<'PY'
import sys, zlib
from pathlib import Path
n = Path(sys.argv[1])
f = n / "observed/b1_stream/p2.logits.bin"; b = bytearray(f.read_bytes()); b[2 * 5] ^= 1; f.write_bytes(bytes(b))
f = n / "observed/b1_stream/p63.kv.z"; k = bytearray(zlib.decompress(f.read_bytes())); k[777] ^= 0x10
f.write_bytes(zlib.compress(bytes(k), 1))
PY
if "$PYTHON" -I -B "$VERIFY" --work "$N" --work-i4 "$N/i4" --out "$N/verify" > "$N/verify.log"; then echo "NEGATIVE CONTROL 1 FAILED: the altered copy passed"; exit 1; fi
# 2. baseline records presented as the streaming schedule
N2="$W/negative_baseline_as_stream"; copy "$N2"
for d in "$N2" "$N2/i4"; do
    rm -r "$d/steps/b1_stream" "$d/observed/b1_stream"
    cp -r "$d/steps/b1_baseline" "$d/steps/b1_stream"; cp -r "$d/observed/b1_baseline" "$d/observed/b1_stream"
done
cp "$N2/plan/b1_baseline.json" "$N2/plan/b1_stream.json"; cp "$N2/plan/sites_b1_baseline.json" "$N2/plan/sites_b1_stream.json"
if "$PYTHON" -I -B "$VERIFY" --work "$N2" --work-i4 "$N2/i4" --out "$N2/verify" > "$N2/verify.log"; then echo "NEGATIVE CONTROL 2 FAILED: baseline records passed as the streaming schedule"; exit 1; fi
# 3. one changed streaming counter
N3="$W/negative_counter"; copy "$N3"
"$PYTHON" -I -B - "$N3" <<'PY'
import json, sys
from pathlib import Path
n = Path(sys.argv[1])
blk = json.loads((n / "steps/b1_stream/block_62.json").read_text())
f = n / "attempts" / blk["attempt"] / "runner_p63.json"
r = json.loads(f.read_text()); r["stream_gemv_beats"] -= 1; f.write_text(json.dumps(r))
PY
if "$PYTHON" -I -B "$VERIFY" --work "$N3" --work-i4 "$N3/i4" --out "$N3/verify" > "$N3/verify.log"; then echo "NEGATIVE CONTROL 3 FAILED: a changed streaming counter passed"; exit 1; fi
# 4. one-cycle records presented as the four-cycle repetition
N4="$W/negative_interval"; copy "$N4"
rm -r "$N4/i4"; mkdir "$N4/i4"; cp -r "$N4/steps" "$N4/attempts" "$N4/observed" "$N4/i4/"
if "$PYTHON" -I -B "$VERIFY" --work "$N4" --work-i4 "$N4/i4" --out "$N4/verify" > "$N4/verify.log"; then echo "NEGATIVE CONTROL 4 FAILED: one-cycle records passed as the four-cycle repetition"; exit 1; fi
# 5. the baseline's runs presented under the streaming plan (the plan says MATMUL.S, the program that ran has none)
N5="$W/negative_baseline_runs_under_stream_plan"; copy "$N5"
for d in "$N5" "$N5/i4"; do
    rm -r "$d/steps/b1_stream" "$d/observed/b1_stream"
    cp -r "$d/steps/b1_baseline" "$d/steps/b1_stream"; cp -r "$d/observed/b1_baseline" "$d/observed/b1_stream"
done
if "$PYTHON" -I -B "$VERIFY" --work "$N5" --work-i4 "$N5/i4" --out "$N5/verify" > "$N5/verify.log"; then echo "NEGATIVE CONTROL 5 FAILED: baseline runs passed under the streaming plan"; exit 1; fi
"$PYTHON" -I -B - "$W" <<'PY'
import json, sys
from pathlib import Path
w = Path(sys.argv[1])
good = json.loads((w / "verify/comparison.json").read_text())
assert good["passed"] and good["schedules_match"], good["failures"][:5]
c = json.loads((w / "negative_outputs/verify/comparison.json").read_text())
rows = {r["position"]: r for r in c["baseline_against_stream"]["1"]}
assert not c["passed"] and not c["schedules_match"]
assert rows[2]["first_logit_difference"]["first_index"] == 5 and rows[63]["first_cache_difference"]["first_index"] == 777
assert all(r["logits_identical"] and r["cache_identical"] for p, r in rows.items() if p not in (2, 63))
print("negative control 1: both altered values were found and named; the copy was rejected")
c = json.loads((w / "negative_baseline_as_stream/verify/comparison.json").read_text())
names = [f["check"] for f in c["failures"]]
want = ("stream options", "the two compiles differ in stream_gemv only", "the streaming decode program differs",
        "every streaming event is one MATMUL.S word", "the two schedules ran different programs", "fewer WBUF reads in the streaming schedule")
assert not c["passed"] and all(any(x in n for n in names) for x in want), names
print("negative control 2: baseline records presented as the streaming schedule were rejected;", len(names),
      "checks failed, among them:", "; ".join(want))
c = json.loads((w / "negative_counter/verify/comparison.json").read_text())
names = [f["check"] for f in c["failures"]]
assert not c["passed"] and any("p63" in n and "streaming beats" in n for n in names), names
print("negative control 3: the changed streaming counter was found:", names[:4])
c = json.loads((w / "negative_interval/verify/comparison.json").read_text())
names = [f["check"] for f in c["failures"]]
assert not c["passed"] and any("--beat-interval 4" in n for n in names), names
print("negative control 4: one-cycle records presented as the four-cycle repetition were rejected:", len(names), "checks failed")
c = json.loads((w / "negative_baseline_runs_under_stream_plan/verify/comparison.json").read_text())
names = [f["check"] for f in c["failures"]]
want = ("MATMUL.S words in the stream that ran", "streaming beats, as the shapes of the MATMUL.S words give",
        "WBUF writes fall by one per streaming beat", "the two schedules ran different programs")
assert not c["passed"] and all(any(x in n for n in names) for x in want), names
print("negative control 5: baseline runs presented under the streaming plan were rejected;", len(names),
      "checks failed, among them:", "; ".join(want))
t = good["decode_totals"]
print("tiny model, unaltered records:", good["checks_run"], "checks, 0 failed; decode cycles baseline", t["baseline_cycles"],
      "stream", t["stream_cycles"], "speedup", round(t["speedup_baseline_over_stream"], 4), "| streaming", t["streaming"],
      "| busy", t["busy_cycles"])
for r in good["memory_speeds"]:
    print(" four cycles per beat:", r["schedule"], "p", r["position"], "cycles", r["cycles"], "outputs identical", r["logits_identical"] and r["cache_identical"])
PY
