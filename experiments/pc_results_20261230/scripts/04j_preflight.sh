#!/bin/bash
# Section 4: software-only pre-check of the GELU companion on a schedule's own GPT-2 124M programs (no hardware run).
# usage: 04j_preflight.sh <batch> <variant> [<variant> ...]
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
batch=$1; shift
for v in "$@"; do
    s4 "$(tree_of "$v")" preflight --work "$S4/gpt2" --model gpt2 --batch "$batch" --variant "$v"
done
