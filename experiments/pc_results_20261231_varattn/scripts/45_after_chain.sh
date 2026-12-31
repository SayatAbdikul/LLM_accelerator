#!/bin/bash
# After the comparison chain (process id in $1) has ended: run the kept program image a second time, directly on
# the runner, under the supervisor.
cd "$(dirname "$0")/.."; source scripts/env.sh
while kill -0 "$1" 2>/dev/null; do sleep 10; done
python3 scripts/sup.py 45_replay_kept --timeout 3600 -- "$PYTHON" -I -B scripts/50_replay_kept.py \
    "$EXP/keep/b16_variable_p63" "$RUNNER" "$EXP/keep_record.json"
echo "kept replay exit $?"
