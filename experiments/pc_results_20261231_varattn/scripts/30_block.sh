#!/bin/bash
# One block of one schedule on the hardware, through the wrapper, under the supervisor (one P-core, memory and
# disk sampled, stopped at the disk limit).  The 64-key step of the variable schedule is the one run kept.
# usage: 30_block.sh JOB_NAME BLOCK VARIANT [RUNNER_ROLE]
set -euo pipefail
source "$(dirname "$0")/env.sh"
job=$1; block=$2; variant=$3; role=${4:-}
keep=(); extra=()
if [ "$variant" = variable ] && [ "$block" = 1 ]; then
    keep=(--keep "$EXP/keep/b16_variable_p63" --keep-tag b16_variable --keep-position 63)
fi
if [ -n "$role" ]; then extra=(--runner-role "$role"); fi
cd "$PATCHED"
export PYTHONPATH="$PATCHED/software:$PATCHED/experiments/attention"
exec python3 "$PKG/scripts/sup.py" "$job" --timeout 9000 -- "$PYTHON" -B "$WRAPPER" "${keep[@]}" -- run \
    --work "$EXP" --model gpt2 --stock-src "$PATCHED" --pilot-src "$PATCHED" --fixtures "$PATCHED/$D" \
    --streams "$SECTION4/streams.json" --batch 16 --variant "$variant" --block "$block" --runner "$RUNNER" "${extra[@]}"
