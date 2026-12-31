#!/bin/bash
# Self-test of the wrapper on the driver's small synthetic model (window 64, batch 16), end to end on the same
# runner: three plans, software history, every block for both vector schedules, the stock block 0, the driver's
# summary and the wrapper's verify.  Synthetic weights: this tests the wrapper, not the trained model.
set -euo pipefail
source "$(dirname "$0")/env.sh"
W="$SCRATCH/tinytest"; test ! -e "$W"
cd "$PATCHED"
export PYTHONPATH="$PATCHED/software:$PATCHED/experiments/attention"
va() { "$PYTHON" -B "$WRAPPER" "${KEEP[@]}" -- "$1" --work "$W" --model tiny --stock-src "$PATCHED" --pilot-src "$PATCHED" \
        --fixtures "$PATCHED/$D" --streams "$SECTION4/streams.json" "${@:2}"; }
KEEP=()
for v in vector variable array; do va compile --batch 16 --variant $v | head -1 | cut -c1-200; done
va bases
va reference --batch 16 | tail -1
for b in 1 0; do
    for v in vector variable; do
        KEEP=(); if [ "$v$b" = variable0 ]; then KEEP=(--keep "$W/keep" --keep-tag b16_variable --keep-position 2); fi
        va run --batch 16 --variant $v --block $b --runner "$RUNNER"
    done
done
KEEP=()
va run --batch 16 --variant array --block 0 --runner "$RUNNER" --runner-role on
va summary --out "$W/summary"
"$PYTHON" -I -B "$VERIFY" --work "$W" --archive-table "$SECTION4/summary/steps.csv" --out "$W/verify" || echo "verify exit $?"
ls "$W/keep"
# Negative control of the verifier: in a copy, one logits bit of the variable schedule at position 2 and one cache
# bit at position 63 are changed; the verifier must fail and name both as the first differing values.
N="$W/negative"; mkdir "$N"
cp -r "$W/plan" "$W/steps" "$W/attempts" "$W/observed" "$W/ref_b16" "$W/summary" "$N/"
"$PYTHON" -I -B - "$N" <<'PY'
import sys, zlib
from pathlib import Path
n = Path(sys.argv[1])
f = n / "observed/b16_variable/p2.logits.bin"; b = bytearray(f.read_bytes()); b[2 * 37] ^= 1; f.write_bytes(bytes(b))
f = n / "observed/b16_variable/p63.kv.z"; k = bytearray(zlib.decompress(f.read_bytes())); k[777] ^= 0x10
f.write_bytes(zlib.compress(bytes(k), 1))
PY
if "$PYTHON" -I -B "$VERIFY" --work "$N" --archive-table "$SECTION4/summary/steps.csv" --out "$N/verify"; then
    echo "NEGATIVE CONTROL FAILED: the altered copy passed"; exit 1
fi
"$PYTHON" -I -B - "$N/verify/comparison.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
rows = {r["position"]: r for r in c["fixed_against_variable"]}
assert not c["passed"] and not c["schedules_match"]
assert rows[2]["first_logit_difference"]["first_index"] == 37 and rows[63]["first_cache_difference"]["first_index"] == 777
assert all(r["logits_identical"] and r["cache_identical"] for p, r in rows.items() if p not in (2, 63))
print("negative control: both altered values were found and named; the copy was rejected")
PY
