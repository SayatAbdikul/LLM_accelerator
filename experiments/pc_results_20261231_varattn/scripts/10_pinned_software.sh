#!/bin/bash
# Inputs by the pinned procedures, from the clean worktree with the committed harness (its clean-source guard holds
# there), one job at a time: the quality-gate export, then model setup, its check against the export, the vector
# plan, the original data address and the batch-16 software history with its negative control.  Software only:
# neither report is a hardware pass.  Every stage compares itself with the archived records.
set -uo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh
H="$PINNED/experiments/simulator_124m/sim124m.py"
ln -s "$CKPT" "$PINNED/$D/gpt2_converted_nanogpt.pt" 2>/dev/null || test -L "$PINNED/$D/gpt2_converted_nanogpt.pt" || exit 1
python3 scripts/sup.py 03_pinned_export --timeout 3600 -- "$PYTHON" -B "$H" replay --src "$PINNED" --work "$PINWORK" \
    --runner "$RUNNER" --software-only || exit 1
python3 scripts/sup.py 04_pinned_vector_software --timeout 7200 -- "$PYTHON" -B "$H" vector --src "$PINNED" \
    --work "$PINWORK" --runner "$RUNNER" --records "$ARCHIVE/section4/records" --software-only
echo "pinned software exit $?"
