#!/bin/bash
# Section 4: batch-1 block 0 was first completed by driver version 2.  Version 3 changes no check, but every step of
# the final data set should come from one driver file, so the version 2 step records are set aside (kept, with
# their attempt folders) and the block is run again.  Nothing is deleted.
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
W="$S4/gpt2"
for tag in b1_array b1_vector; do
    src="$W/steps/$tag/block_0.json"; dst="$W/steps_v2/$tag/block_0.json"
    test -f "$src"; test ! -e "$dst"
    grep -q '"driver_version": 2' "$src"
    mkdir -p "$(dirname "$dst")"; mv "$src" "$dst"; echo "set aside: $dst"
done
