#!/bin/bash
# The driver's own summary of the one-cycle-per-beat records (through the wrapper, which only registers the schedule
# names), then the independent verification of both memory speeds, with the simulator's peak memory per step as
# measured from outside the wrapper and the first package's batch-1 stock rows as a control.
# usage: 31_verify.sh OUT_NAME   -> $PKG/verify/<OUT_NAME>/{summary,verify,simulator_memory.json}
set -uo pipefail
source "$(dirname "$0")/env.sh"
out="$PKG/verify/$1"; test ! -e "$out" || exit 1
cd "$SRC"
export PYTHONPATH="$SRC/software:$SRC/experiments/attention"
rm -rf "$EXP/summary"
"$PYTHON" -B "$WRAPPER" -- summary --work "$EXP" --model gpt2 --stock-src "$SRC" --pilot-src "$SRC" \
    --fixtures "$SRC/$D" --streams "$SECTION4/streams.json" --out "$EXP/summary"
echo "driver summary exit $?"
mkdir -p "$out"
works=("1=$EXP"); extra=()
if [ -d "$EXP4/steps" ]; then works+=("4=$EXP4"); extra=(--work-i4 "$EXP4"); fi
python3 -I -B "$PKG/scripts/36_memory_table.py" "$out/simulator_memory.json" "$PKG/logs/simulator_memory.jsonl" "$PKG/runs" "${works[@]}"
"$PYTHON" -I -B "$VERIFY" --work "$EXP" "${extra[@]}" --memory "$out/simulator_memory.json" \
    --archived-steps "$ARCHIVE/section4/summary/steps.csv" \
    --runner-sha256 "$(sha256sum "$RUNNER" | cut -d' ' -f1)" --out "$out/verify"
status=$?
if [ -d "$EXP/summary" ]; then cp -r "$EXP/summary" "$out/summary"; fi
echo "verify exit $status"; exit $status
