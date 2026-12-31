#!/bin/bash
# The whole matched comparison, one heavy job at a time: plans, then block 1 (early result), 3, 2 and 0 for the
# fixed and the variable schedule, then the stock program's block 0 on the same runner.  A failing block does not
# stop the independent ones; every exit status is logged.
set -uo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh
python3 scripts/sup.py 11_prepare_plans --timeout 3600 -- bash scripts/20_prepare.sh || { echo "prepare failed"; exit 1; }
n=20
for block in 1 3 2 0; do
    for variant in vector variable; do
        bash scripts/30_block.sh "${n}_block${block}_${variant}" "$block" "$variant"; echo "block $block $variant exit $?"
        n=$((n + 1))
    done
    if [ "$block" = 1 ]; then
        python3 scripts/sup.py 22b_early_verify --timeout 1800 -- bash scripts/31_verify.sh early_block1; echo "early verify exit $? (incomplete by design)"
    fi
done
bash scripts/30_block.sh "${n}_block0_array_on" 0 array on; echo "block 0 array exit $?"
python3 scripts/sup.py 29_verify --timeout 3600 -- bash scripts/31_verify.sh final; echo "final verify exit $?"
