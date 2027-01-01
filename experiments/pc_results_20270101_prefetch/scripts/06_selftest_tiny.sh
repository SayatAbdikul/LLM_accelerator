#!/bin/bash
# Self-test of the wrapper and the verifier on the driver's small synthetic model (window 64, batch 16), end to end
# on the same simulator: three plans, software history, every block for both schedules, the stock block 0, the
# driver's summary and the independent verification.  Synthetic weights: this tests the tooling, not the trained
# model.  Then three negative controls of the verifier, each on a copy of the records:
#   1. one logits bit (position 2) and one cache bit (position 63) of the prefetch schedule are changed;
#   2. the serial schedule's records are presented as the prefetch schedule;
#   3. one DMA counter of one prefetch step is changed.
# Each copy must be rejected, for the stated reason.
set -euo pipefail
source "$(dirname "$0")/env.sh"
W="$SCRATCH/tinytest"; test ! -e "$W"
cd "$SRC"
export PYTHONPATH="$SRC/software:$SRC/experiments/attention"
kp() { "$PYTHON" -B "$WRAPPER" -- "$1" --work "$W" --model tiny --stock-src "$SRC" --pilot-src "$SRC" \
        --fixtures "$SRC/$D" --streams "$SECTION4/streams.json" "${@:2}"; }
for v in variable prefetch array; do kp compile --batch 16 --variant $v | head -1 | cut -c1-200; done
kp bases
kp reference --batch 16 | tail -1
for b in 1 0; do
    for v in variable prefetch; do kp run --batch 16 --variant $v --block $b --runner "$RUNNER" | tail -1 | cut -c1-200; done
done
kp run --batch 16 --variant array --block 0 --runner "$RUNNER" --runner-role on | tail -1 | cut -c1-200
kp summary --out "$W/summary"
"$PYTHON" -I -B "$VERIFY" --work "$W" --out "$W/verify" --runner-sha256 "$(sha256sum "$RUNNER" | cut -d' ' -f1)"
echo "verify exit $?"
copy() { mkdir "$1"; cp -r "$W/plan" "$W/steps" "$W/attempts" "$W/observed" "$W/ref_b16" "$1/"; }
# 1. changed outputs
N="$W/negative_outputs"; copy "$N"
"$PYTHON" -I -B - "$N" <<'PY'
import sys, zlib
from pathlib import Path
n = Path(sys.argv[1])
f = n / "observed/b16_prefetch/p2.logits.bin"; b = bytearray(f.read_bytes()); b[2 * 37] ^= 1; f.write_bytes(bytes(b))
f = n / "observed/b16_prefetch/p63.kv.z"; k = bytearray(zlib.decompress(f.read_bytes())); k[777] ^= 0x10
f.write_bytes(zlib.compress(bytes(k), 1))
PY
if "$PYTHON" -I -B "$VERIFY" --work "$N" --out "$N/verify" > "$N/verify.log"; then echo "NEGATIVE CONTROL 1 FAILED: the altered copy passed"; exit 1; fi
# 2. serial records presented as the prefetch schedule
N2="$W/negative_serial_as_prefetch"; copy "$N2"
rm -r "$N2/steps/b16_prefetch" "$N2/observed/b16_prefetch"
cp -r "$N2/steps/b16_variable" "$N2/steps/b16_prefetch"; cp -r "$N2/observed/b16_variable" "$N2/observed/b16_prefetch"
cp "$N2/plan/b16_variable.json" "$N2/plan/b16_prefetch.json"; cp "$N2/plan/sites_b16_variable.json" "$N2/plan/sites_b16_prefetch.json"
if "$PYTHON" -I -B "$VERIFY" --work "$N2" --out "$N2/verify" > "$N2/verify.log"; then echo "NEGATIVE CONTROL 2 FAILED: serial records passed as prefetch"; exit 1; fi
# 3. one changed DMA counter
N3="$W/negative_counter"; copy "$N3"
"$PYTHON" -I -B - "$N3" <<'PY'
import json, sys
from pathlib import Path
n = Path(sys.argv[1])
blk = json.loads((n / "steps/b16_prefetch/block_62.json").read_text())
f = n / "attempts" / blk["attempt"] / "runner_p63.json"
r = json.loads(f.read_text()); r["dma"]["read_bytes"] += 16; f.write_text(json.dumps(r))
PY
if "$PYTHON" -I -B "$VERIFY" --work "$N3" --out "$N3/verify" > "$N3/verify.log"; then echo "NEGATIVE CONTROL 3 FAILED: a changed DMA counter passed"; exit 1; fi
"$PYTHON" -I -B - "$W" <<'PY'
import json, sys
from pathlib import Path
w = Path(sys.argv[1])
good = json.loads((w / "verify/comparison.json").read_text())
assert good["passed"] and good["schedules_match"], good["failures"][:5]
c = json.loads((w / "negative_outputs/verify/comparison.json").read_text())
rows = {r["position"]: r for r in c["serial_against_prefetch"]}
assert not c["passed"] and not c["schedules_match"]
assert rows[2]["first_logit_difference"]["first_index"] == 37 and rows[63]["first_cache_difference"]["first_index"] == 777
assert all(r["logits_identical"] and r["cache_identical"] for p, r in rows.items() if p not in (2, 63))
print("negative control 1: both altered values were found and named; the copy was rejected")
c = json.loads((w / "negative_serial_as_prefetch/verify/comparison.json").read_text())
names = [f["check"] for f in c["failures"]]
want = ("prefetch schedule options", "key prefetch enabled in every packed group", "the prefetch decode program differs",
        "vector/DMA overlap cycles counted in the prefetch schedule", "issues the next head's key load before the vector wait",
        "the two schedules ran different programs")
assert not c["passed"] and all(any(x in n for n in names) for x in want), names
print("negative control 2: serial records presented as prefetch were rejected;", len(names), "checks failed, among them:",
      "; ".join(x for x in want))
c = json.loads((w / "negative_counter/verify/comparison.json").read_text())
names = [f["check"] for f in c["failures"]]
assert not c["passed"] and any("p63: DMA traffic" in n for n in names), names
print("negative control 3: the changed DMA counter was found:", [n for n in names][:3])
t = good["decode_totals"]
print("tiny model, unaltered records:", good["checks_run"], "checks, 0 failed; decode cycles serial", t["serial_cycles"],
      "prefetch", t["prefetch_cycles"], "overlap", t["vector_dma_overlap_cycles"])
PY
