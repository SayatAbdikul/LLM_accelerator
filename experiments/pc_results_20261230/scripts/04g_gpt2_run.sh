#!/bin/bash
# Section 4: one schedule, one block of consecutive positions, on its runner.
# usage: 04g_gpt2_run.sh <batch> <variant> <block 0..3> [extra driver options]
# Blocks: 0 = positions 0-2 (empty history), 1 = 62-63, 2 = 254-255, 3 = 510-511 (each from the software checkpoint).
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
W="$S4/gpt2"
batch=$1; v=$2; blk=$3; shift 3
case "$v" in array) r="$RUN1G_OFF" ;; vector) r="$RUN1G_ON" ;; *) r="$RUN1G_PILOT" ;; esac
s4 "$(tree_of "$v")" run --work "$W" --model gpt2 --batch "$batch" --variant "$v" --block "$blk" --runner "$r" "$@"
