#!/bin/bash
# Section 4: rotate and calibrate GPT-2 124M exactly as the quality gate does and cache the result (setup), then
# prove it is the model section 2 compiled: same scales digest and the same three program digests at section 2's
# window (check).   usage: 04d_gpt2_setup.sh setup | check
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
W="$S4/gpt2"
case "$1" in
setup)
    for i in $(seq 60); do test -L "$FIX/gpt2_converted_nanogpt.pt" && break; sleep 5; done
    test -L "$FIX/gpt2_converted_nanogpt.pt"
    test ! -e "$W/model"
    mkdir -p "$W"
    s4 stock setup --work "$W" --model gpt2 ;;
check)
    test -e "$SCRATCH/quality/report.json"
    s4 stock check-setup --work "$W" --model gpt2 --quality-report "$SCRATCH/quality/report.json"
    echo "setup verified against the quality gate" ;;
*) exit 2 ;;
esac
