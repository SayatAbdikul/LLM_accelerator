#!/bin/bash
# Section 4: software history at the actual batch size on the golden simulator (unpatched tree, stock schedule).
# Empty history at start; complete cache checkpoints after 62, 254 and 510 tokens; targets at the nine positions.
# usage: 04f_gpt2_reference.sh <batch> [--last N] [--resume]
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
W="$S4/gpt2"
batch=$1; shift
s4 stock reference --work "$W" --model gpt2 --batch "$batch" "$@"
