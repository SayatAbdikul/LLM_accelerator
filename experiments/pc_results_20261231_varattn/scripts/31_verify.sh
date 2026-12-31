#!/bin/bash
# The driver's own summary (through the wrapper, which only registers the schedule name), then the wrapper's
# independent verification, with the simulator's peak memory per step as measured from outside the wrapper.
# usage: 31_verify.sh OUT_NAME   -> $EXP/<OUT_NAME>/{summary,verify,simulator_memory.json}
set -uo pipefail
source "$(dirname "$0")/env.sh"
out="$EXP/$1"; test ! -e "$out" || exit 1
cd "$PATCHED"
export PYTHONPATH="$PATCHED/software:$PATCHED/experiments/attention"
rm -rf "$EXP/summary"
"$PYTHON" -B "$WRAPPER" -- summary --work "$EXP" --model gpt2 --stock-src "$PATCHED" --pilot-src "$PATCHED" \
    --fixtures "$PATCHED/$D" --streams "$SECTION4/streams.json" --out "$EXP/summary"
echo "driver summary exit $?"
mkdir -p "$out"
python3 -I -B "$PKG/scripts/36_memory_table.py" "$EXP" "$PKG/logs/simulator_memory.jsonl" "$PKG/runs" "$out/simulator_memory.json"
"$PYTHON" -I -B "$VERIFY" --work "$EXP" --archive-table "$SECTION4/summary/steps.csv" \
    --archive-records "$ARCHIVE/section4/records" --memory "$out/simulator_memory.json" --out "$out/verify"
status=$?
cp -r "$EXP/summary" "$out/summary"
echo "verify exit $status"; exit $status
