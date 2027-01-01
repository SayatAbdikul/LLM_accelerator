#!/bin/bash
# Self-test of the wrapper and the verifier on the driver's small synthetic model (window 64, batch 1), end to end
# on the same simulator: three plans, software history, every block for both schedules at one core cycle per read
# beat, the block of positions 62 and 63 again at four, the stock program's blocks, the driver's summary and the
# independent verification.  Synthetic weights: this tests the tooling, not the trained model.  Then four negative
# controls of the verifier, each on a copy of the records:
#   1. one logits bit (position 2) and one cache bit (position 63) of the streaming schedule are changed;
#   2. the baseline's records (a program without MATMUL.S) are presented as the streaming schedule;
#   3. one streaming counter of one step is changed;
#   4. the four-cycle records are replaced by the one-cycle records.
# Each copy must be rejected, for the stated reason.
set -euo pipefail
source "$(dirname "$0")/env.sh"
W="$SCRATCH/tinytest"; W4="$SCRATCH/tinytest_i4"; test ! -e "$W"; test ! -e "$W4"
cd "$SRC"
export PYTHONPATH="$SRC/software:$SRC/experiments/attention"
WORK="$W"
sg() { "$PYTHON" -B "$WRAPPER" -- "$1" --work "$WORK" --model tiny --stock-src "$SRC" --pilot-src "$SRC" \
        --fixtures "$SRC/$D" --streams "$SECTION4/streams.json" "${@:2}"; }
for v in baseline stream array; do sg compile --batch 1 --variant $v | head -1 | cut -c1-200; done
sg bases
sg reference --batch 1 | tail -1
for b in 1 0; do
    for v in baseline stream; do sg run --batch 1 --variant $v --block $b --runner "$RUNNER" | tail -1 | cut -c1-200; done
done
for b in 0 1; do sg run --batch 1 --variant array --block $b --runner "$RUNNER" --runner-role on | tail -1 | cut -c1-200; done
sg summary --out "$W/summary"
mkdir "$W4"; ln -s "$W/plan" "$W4/plan"; ln -s "$W/ref_b1" "$W4/ref_b1"
WORK="$W4"
for v in baseline stream; do SG_BEAT_INTERVAL=4 sg run --batch 1 --variant $v --block 1 --runner "$RUNNER" | tail -1 | cut -c1-200; done
echo "runs complete; verification and negative controls: scripts/06b_selftest_verify.sh"
