#!/bin/bash
# Section 4, small case again for driver version 2 (s4.py; version 1 is kept as s4_v1.py).  Same steps as
# 04b_tiny_selftest.sh from "driver, no relocation" on, in fresh work directories, with the runners, plans and
# software references of the first self-test (they do not depend on the driver version; the driver re-checks every
# program hash against the plan).  The attention experiment's own results in $S4_PILOT are the comparison target.
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
cd "$STOCK_SRC"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
grep -c '^DRIVER_VERSION = 2$' "$PKG/section4/driver/s4.py"
sha256sum "$PKG/section4/driver/s4.py" "$RUN16_PILOT" "$RUN16_OFF" "$RUN16_ON"
runner_of() { case "$1" in array) echo "$RUN16_OFF" ;; vector) echo "$RUN16_ON" ;; *) echo "$RUN16_PILOT" ;; esac; }
W0="$S4/tiny"
W="$S4/tiny_v2"; test ! -e "$W"; mkdir -p "$W"; cp -r "$W0/plan" "$W0/ref_b1" "$W0/ref_b16" "$W/"
echo "=== driver v2, no relocation (programs identical to the attention experiment's) ==="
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
echo "=== driver v2, relocated to one data address per batch size ==="
R="$S4/tiny_v2_reloc"; test ! -e "$R"; mkdir -p "$R"; cp -r "$W0/plan" "$W0/ref_b1" "$W0/ref_b16" "$R/"
for v in separate_full separate_live packed_full packed_live stock_full packed_trim array vector; do
    s4 "$(tree_of $v)" run --work "$R" --model tiny --batch 16 --variant "$v" --block 1 \
        --runner "$(runner_of $v)" --max-cycles 6000000 --min-free-gib 2
done
for v in array vector; do
    s4 "$(tree_of $v)" run --work "$R" --model tiny --batch 1 --variant "$v" --block 1 \
        --runner "$(runner_of $v)" --max-cycles 6000000 --min-free-gib 2
done
s4 stock summary --work "$R" --model tiny --out "$R/summary"
echo "=== the two driver versions give the same step results on the small case ==="
"$PYTHON" -B - "$W0/summary" "$W/summary" "$S4/tiny_reloc/summary" "$R/summary" <<'PY'
import csv, sys
def load(d):
    rows = list(csv.DictReader(open(d + "/steps.csv")))
    return {(r["batch"], r["tag"], r["position"]): r for r in rows}
keys = ("cycles", "program_sha256", "logits_sha256", "kv_sha256")
for old, new in ((sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])):
    a, b = load(old), load(new)
    assert a.keys() == b.keys() and a, (len(a), len(b))
    bad = [k for k in a if any(a[k][f] != b[k][f] for f in keys)]
    exact = sum(b[k]["hw_image_equals_software"] == "True" for k in b)
    print(f"{len(a)} steps, {len(bad)} differing between driver versions, {exact} with the hardware image equal to the software run")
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
