#!/bin/bash
# Section 2, software quality gate on the current revision, command as given. Exit 0 only for a passed gate.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$SCRATCH/current"
export PYTHONPATH="$PWD/software"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
# the section 1 job for this revision creates the link; when jobs run side by side, wait briefly for it
for i in $(seq 60); do test -L "$D/gpt2_converted_nanogpt.pt" && break; sleep 5; done
test -L "$D/gpt2_converted_nanogpt.pt"
test ! -e "$SCRATCH/quality"
"$PYTHON" software/tools/w8a16_quality_gate.py \
  --checkpoint "$D/gpt2_converted_nanogpt.pt" --tokenizer-dir "$D/hf_gpt2" \
  --calibration-text "$D/wikitext2_stage5_calibration.txt" \
  --eval-text "$D/wikitext2_stage5_eval.txt" \
  --ptq-preset weight_only_int8_quarot --max-fp32-ppl-increase-percent 5 \
  --max-eval-tokens 257 --rtl-export-steps 3 --out "$SCRATCH/quality"
