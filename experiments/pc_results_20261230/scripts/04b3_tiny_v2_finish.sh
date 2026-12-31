#!/bin/bash
# Section 4, small case, driver version 2: the two last parts of 04b2_tiny_selftest_v2.sh.  That job completed every
# driver run and both summaries, then stopped in its version-comparison step: the step read the summaries' steps.csv,
# and version 1's CSV writer put a dictionary with commas into one unquoted field.  The CSV writer is fixed; this
# script rewrites both summaries into new folders, compares the two driver versions from the step records
# themselves, and runs the negative control.  No hardware step is repeated.
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
cd "$STOCK_SRC"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
sha256sum "$PKG/section4/driver/s4.py"
W0="$S4/tiny"; W="$S4/tiny_v2"; R0="$S4/tiny_reloc"; R="$S4/tiny_v2_reloc"
grep -c 'hardware against the plain software run' "$PKG/logs/04b2_tiny_selftest_v2.log"
test ! -e "$W/summary2"; test ! -e "$R/summary2"
s4 stock summary --work "$W" --model tiny --out "$W/summary2"
s4 stock summary --work "$R" --model tiny --out "$R/summary2"
"$PYTHON" -B - "$W/summary2/steps.csv" "$R/summary2/steps.csv" <<'PY'
import csv, sys
for f in sys.argv[1:]:
    rows = list(csv.DictReader(open(f)))
    assert rows and all(None not in r and None not in r.values() for r in rows), "ragged CSV"
    assert all(len(r["program_sha256"]) == 64 and len(r["kv_sha256"]) == 64 and r["cycles"].isdigit() for r in rows)
    print(f.split("/")[-3], len(rows), "rows,", len(rows[0]), "columns, parsed cleanly")
PY
echo "=== the two driver versions give the same step results on the small case ==="
"$PYTHON" -B - "$W0" "$W" "$R0" "$R" <<'PY'
import json, sys
from pathlib import Path
def load(work):
    out = {}
    for f in sorted((Path(work) / "steps").glob("*/block_*.json")):
        for s in json.loads(f.read_text())["steps"]:
            h, w = s["hardware"], s["software"]
            out[(f.parent.name, s["position"])] = (
                {"cycles": h["cycles"], "program": s["program_sha256"], "weights": s["weights_sha256"],
                 "input_cache": s["input_kv_sha256"], "hardware_data": h["data_sha256"],
                 "hardware_logits": h["logits_sha256"], "hardware_cache": h["kv_sha256"],
                 "software_data": w["data_sha256"], "software_logits": w["logits_sha256"],
                 "software_cache": w["kv_sha256"], "retired": h["retired_instructions"],
                 "dma_bytes": h["dma"]["accepted_bytes"], "vector_dispatches": h["vector_dispatches"]},
                bool(h["equals_software_data"]), s.get("driver_version", 1))
    return out
for old, new in ((sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])):
    a, b = load(old), load(new)
    assert a and a.keys() == b.keys(), (len(a), len(b))
    assert {v[2] for v in a.values()} == {1} and {v[2] for v in b.values()} == {2}
    bad = [k for k in a if a[k][0] != b[k][0]]
    exact = sum(v[1] for v in b.values())
    print(f"{len(a)} steps: {len(bad)} differ between driver versions (13 fields each: cycles, program, weights, input "
          f"cache, hardware and software data, logits and cache digests, counters); {exact} have the hardware image "
          f"equal to the plain software run")
    assert not bad and exact == len(b), bad[:3]
PY
echo "=== negative control: row-limited program on the vector-capable runner without the pilot change ==="
if s4 pilot run --work "$R" --model tiny --batch 16 --variant packed_live --block 0 --runner "$RUN16_ON" \
        --runner-role on --max-cycles 6000000 --min-free-gib 2 > "$R/negative_control.log" 2>&1; then
    echo "NEGATIVE CONTROL NOT DETECTED"; exit 1
fi
grep -c 'CHECK FAILED' "$R/negative_control.log"; grep 'CHECK FAILED' "$R/negative_control.log" | tail -1 | cut -c1-300
test -z "$(git status --porcelain)"
echo "tiny self-test (driver v2) done"
