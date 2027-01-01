#!/bin/bash
# The whole matched comparison, one heavy job at a time.
#   1. one core cycle per read beat: the 64-key block (1) and the 512-key block (3) for the baseline and the
#      streaming schedule, with an early verification; then blocks 2 and 0.  The complete run files of position 511
#      of both schedules are kept for a replay.
#   2. four core cycles per read beat: blocks 1 (positions 62, 63) and 3 (positions 510, 511) again for both
#      schedules, each from the same software checkpoint and continuing from its own hardware cache.
#   3. the stock program's four blocks on the same simulator (its program made the software history).
#   4. the driver's summary and the independent verification.
# A failing block does not stop the independent ones; every exit status is logged.
set -uo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh
n=20
for block in 1 3 2 0; do
    for variant in baseline stream; do
        keep=""; if [ "$block" = 3 ]; then keep=511; fi
        bash scripts/30_block.sh "${n}_block${block}_${variant}" "$block" "$variant" "" 1 "$keep"; echo "block $block $variant exit $?"
        n=$((n + 1))
    done
    if [ "$block" = 3 ]; then
        python3 scripts/sup.py 24a_early_verify --timeout 1800 -- bash scripts/31_verify.sh early_blocks_1_3; echo "early verify exit $? (incomplete by design)"
    fi
done
for block in 1 3; do
    for variant in baseline stream; do
        bash scripts/30_block.sh "${n}_block${block}_${variant}_interval4" "$block" "$variant" "" 4; echo "block $block $variant interval 4 exit $?"
        n=$((n + 1))
    done
done
for block in 0 1 2 3; do
    bash scripts/30_block.sh "${n}_block${block}_array_on" "$block" array on; echo "block $block array exit $?"
    n=$((n + 1))
done
python3 scripts/sup.py 39_verify --timeout 3600 -- bash scripts/31_verify.sh final; echo "final verify exit $?"
