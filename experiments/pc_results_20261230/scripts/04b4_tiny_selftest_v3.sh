#!/bin/bash
# Section 4, small case again for driver version 3 (s4.py; versions 1 and 2 are kept as s4_v1.py, s4_v2.py).  Same steps as
# 04b_tiny_selftest.sh from "driver, no relocation" on, in fresh work directories, with the runners, plans and
# software references of the first self-test (they do not depend on the driver version; the driver re-checks every
# program hash against the plan).  The attention experiment's own results in $S4_PILOT are the comparison target.
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
cd "$STOCK_SRC"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
grep -c '^DRIVER_VERSION = 3$' "$PKG/section4/driver/s4.py"
sha256sum "$PKG/section4/driver/s4.py" "$RUN16_PILOT" "$RUN16_OFF" "$RUN16_ON"
runner_of() { case "$1" in array) echo "$RUN16_OFF" ;; vector) echo "$RUN16_ON" ;; *) echo "$RUN16_PILOT" ;; esac; }
W0="$S4/tiny"
W="$S4/tiny_v3"; test ! -e "$W"; mkdir -p "$W"; cp -r "$W0/plan" "$W0/ref_b1" "$W0/ref_b16" "$W/"
echo "=== driver v3, no relocation (programs identical to the attention experiment's) ==="
for v in separate_full separate_live packed_full packed_live separate_skip_zero_full separate_skip_zero_live \
         stock_full packed_trim array vector; do
    for blk in 0 1; do
        s4 "$(tree_of $v)" run --work "$W" --model tiny --batch 16 --variant "$v" --block "$blk" \
            --runner "$(runner_of $v)" --no-relocate --max-cycles 6000000 --min-free-gib 2
    done
done
for v in stock_full array vector; do
    for blk in 0 1; do
        s4 "$(tree_of $v)" run --work "$W" --model tiny --batch 1 --variant "$v" --block "$blk" \
            --runner "$(runner_of $v)" --no-relocate --max-cycles 6000000 --min-free-gib 2
    done
done
"$PYTHON" -B "$PKG/section4/driver/tiny_compare.py" "$W" "$S4_PILOT" --hardware
s4 stock summary --work "$W" --model tiny --out "$W/summary"
echo "=== driver v3, relocated to one data address per batch size ==="
R="$S4/tiny_v3_reloc"; test ! -e "$R"; mkdir -p "$R"; cp -r "$W0/plan" "$W0/ref_b1" "$W0/ref_b16" "$R/"
for v in separate_full separate_live packed_full packed_live stock_full packed_trim array vector; do
    s4 "$(tree_of $v)" run --work "$R" --model tiny --batch 16 --variant "$v" --block 1 \
        --runner "$(runner_of $v)" --max-cycles 6000000 --min-free-gib 2
done
for v in array vector; do
    s4 "$(tree_of $v)" run --work "$R" --model tiny --batch 1 --variant "$v" --block 1 \
        --runner "$(runner_of $v)" --max-cycles 6000000 --min-free-gib 2
done
s4 stock summary --work "$R" --model tiny --out "$R/summary"
"$PYTHON" -B - "$W/summary/steps.csv" "$R/summary/steps.csv" <<'PY'
import csv, sys
for f in sys.argv[1:]:
    rows = list(csv.DictReader(open(f)))
    assert rows and all(None not in r and None not in r.values() for r in rows), "ragged CSV"
    assert all(len(r["program_sha256"]) == 64 and len(r["kv_sha256"]) == 64 and r["cycles"].isdigit() for r in rows)
    print(f.split("/")[-3], len(rows), "rows,", len(rows[0]), "columns, parsed cleanly")
PY
echo "=== the two driver versions give the same step results on the small case ==="
"$PYTHON" -B - "$W0" "$W" "$S4/tiny_reloc" "$R" <<'PY'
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
    assert {v[2] for v in a.values()} == {1} and {v[2] for v in b.values()} == {3}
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
echo "tiny self-test (driver v3) done"
