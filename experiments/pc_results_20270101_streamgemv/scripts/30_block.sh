#!/bin/bash
# One block of one schedule on the hardware, through the wrapper, under the supervisor (one P-core, memory and
# disk sampled, stopped at the disk limit).
# usage: 30_block.sh JOB_NAME BLOCK VARIANT [RUNNER_ROLE] [BEAT_INTERVAL] [KEEP_POSITIONS]
#   BEAT_INTERVAL 1 (default) runs in $EXP, 4 in $EXP4 (a second record folder that links the same model, software
#   history and plans).  KEEP_POSITIONS: positions whose complete run files are kept under $PKG/kept_replay.
set -euo pipefail
source "$(dirname "$0")/env.sh"
job=$1; block=$2; variant=$3; role=${4:-}; interval=${5:-1}; keep=${6:-}
extra=()
if [ -n "$role" ]; then extra=(--runner-role "$role"); fi
work="$EXP"
if [ "$interval" != 1 ]; then
    work="$EXP4"
    if [ ! -e "$work" ]; then
        mkdir "$work"; for d in model ref_b1 plan; do ln -s "$EXP/$d" "$work/$d"; done
    fi
fi
export SG_BEAT_INTERVAL="$interval"
if [ -n "$keep" ]; then export SG_KEEP_DIR="$PKG/kept_replay" SG_KEEP_POSITIONS="$keep"; mkdir -p "$SG_KEEP_DIR"; fi
cd "$SRC"
export PYTHONPATH="$SRC/software:$SRC/experiments/attention"
exec python3 "$PKG/scripts/sup.py" "$job" --timeout 9000 -- "$PYTHON" -B "$WRAPPER" -- run \
    --work "$work" --model gpt2 --stock-src "$SRC" --pilot-src "$SRC" --fixtures "$SRC/$D" \
    --streams "$SECTION4/streams.json" --batch 1 --variant "$variant" --block "$block" --runner "$RUNNER" "${extra[@]}"
