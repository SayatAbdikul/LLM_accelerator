#!/bin/bash
# Section 1 companion run: capture counts, cycle counts and a per-tensor survey for the 124M co-simulation.
# Usage: 01f_detail.sh <stock|current> [suffix]   (after 01e has passed for that worktree; same runner and fixture link)
# The optional suffix names a further pass (output 124m_<tree>.detail<suffix>.json); an existing output is never overwritten.
set -euo pipefail
source "$(dirname "$0")/env.sh"
tree=$1; W="$SCRATCH/$tree"
test -L "$W/$D/gpt2_converted_nanogpt.pt"
test -x "$W/rtl/verilator/build/run_program_synth/Vtaccel_top"
grep -q "one executed pass on $tree" "$PKG/logs/01e_124m_$tree.log"
sha256sum "$W/rtl/verilator/build/run_program_synth/Vtaccel_top"
cd "$W/software"
PYTHONPATH="$W/software" "$PYTHON" "$PKG/section1/driver/detail_124m.py" "$PKG/section1/124m_$tree.detail${2:-}.json"
git -C "$W" status --porcelain | grep -v 'gpt2_converted_nanogpt.pt$' | head -5 || true
