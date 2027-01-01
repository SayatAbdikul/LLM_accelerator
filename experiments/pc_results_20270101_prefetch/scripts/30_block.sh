#!/bin/bash
# One block of one schedule on the hardware, through the wrapper, under the supervisor (one P-core, memory and
# disk sampled, stopped at the disk limit).
# usage: 30_block.sh JOB_NAME BLOCK VARIANT [RUNNER_ROLE]
set -euo pipefail
source "$(dirname "$0")/env.sh"
job=$1; block=$2; variant=$3; role=${4:-}
extra=()
if [ -n "$role" ]; then extra=(--runner-role "$role"); fi
cd "$SRC"
export PYTHONPATH="$SRC/software:$SRC/experiments/attention"
exec python3 "$PKG/scripts/sup.py" "$job" --timeout 9000 -- "$PYTHON" -B "$WRAPPER" -- run \
    --work "$EXP" --model gpt2 --stock-src "$SRC" --pilot-src "$SRC" --fixtures "$SRC/$D" \
    --streams "$SECTION4/streams.json" --batch 16 --variant "$variant" --block "$block" --runner "$RUNNER" "${extra[@]}"
