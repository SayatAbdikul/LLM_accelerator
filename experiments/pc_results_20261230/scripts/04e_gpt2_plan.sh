#!/bin/bash
# Section 4: compile every schedule once at the 512-key window (plan records), record which scale names fall back to
# defaults, and fix one common data address per batch size.
# usage: 04e_gpt2_plan.sh <batch> <variant>...      then      04e_gpt2_plan.sh bases
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
W="$S4/gpt2"
if [ "$1" = bases ]; then
    s4 stock bases --work "$W" --model gpt2
    exit 0
fi
batch=$1; shift
for v in "$@"; do
    echo "=== plan b$batch $v ==="
    s4 "$(tree_of "$v")" compile --work "$W" --model gpt2 --batch "$batch" --variant "$v"
done
