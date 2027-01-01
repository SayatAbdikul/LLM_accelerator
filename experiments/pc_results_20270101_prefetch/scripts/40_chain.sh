#!/bin/bash
# The whole matched comparison, one heavy job at a time: plans, then the 64-key block (1) and the 512-key block (3)
# for the serial and the prefetch schedule with an early verification, then blocks 2 and 0, then the stock program's
# block 0 on the same simulator (its hardware outputs at positions 0 to 2, where the inputs of positions 1 and 2 are
# hardware caches).  A failing block does not stop the independent ones; every exit status is logged.
set -uo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh
python3 scripts/sup.py 11_prepare_plans --timeout 3600 -- bash scripts/20_prepare.sh || { echo "prepare failed"; exit 1; }
n=20
for block in 1 3 2 0; do
    for variant in variable prefetch; do
        bash scripts/30_block.sh "${n}_block${block}_${variant}" "$block" "$variant"; echo "block $block $variant exit $?"
        n=$((n + 1))
    done
    if [ "$block" = 3 ]; then
        python3 scripts/sup.py 24b_early_verify --timeout 1800 -- bash scripts/31_verify.sh early_blocks_1_3; echo "early verify exit $? (incomplete by design)"
    fi
done
bash scripts/30_block.sh "${n}_block0_array_on" 0 array on; echo "block 0 array exit $?"
python3 scripts/sup.py 29_verify --timeout 3600 -- bash scripts/31_verify.sh final; echo "final verify exit $?"
