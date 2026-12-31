#!/bin/bash
# The one regular 1 GiB runner used by every hardware run here: GCC, the vector unit set explicitly, assertions,
# fetch buffer, synthesizable helper and SFU (the Makefile's run_program_synth target).  Built from the clean
# worktree after both worktrees exist, so that it is newer than the RTL files of either (the driver checks this).
set -euo pipefail
source "$(dirname "$0")/env.sh"
B="$SCRATCH/build"; test ! -e "$B"
test -z "$(git -C "$PINNED" status --porcelain -- rtl)"; test -z "$(git -C "$PATCHED" status --porcelain -- rtl)"
diff -r -q "$PINNED/rtl" "$PATCHED/rtl"                          # the same RTL, byte for byte
cd "$PINNED"; test "$(git rev-parse HEAD)" = "$REV"
make -C rtl/verilator -j1 BUILD_DIR="$B" DRAM_SIZE_124M=1073741824 \
    VERILATOR="verilator -GGEMV_ENABLE=\"1'b1\"" run_program_synth
test -x "$RUNNER"; test -f "$B/run_program_synth/Vtaccel_top__verFiles.dat"
sha256sum "$RUNNER" | sed "s#$SCRATCH#<scratch>#"
echo "verilator arguments: $(grep '^C "' "$B/run_program_synth/Vtaccel_top__verFiles.dat" | tr ' ' '\n' | grep -- '^-G\|^-D\|^--x-\|^-O\|^--threads\|^--assert\|^--timing\|^-CFLAGS' | tr '\n' ' ')"
du -sb "$B" | cut -f1
test -z "$(git status --porcelain -- rtl software)"
for t in "$PINNED" "$PATCHED"; do
    PYTHONPATH="$t/software" "$PYTHON" -B -c "
import sys; from pathlib import Path
from tools.benchmark_support import check_runner_freshness
check_runner_freshness(Path(sys.argv[1]), Path(sys.argv[2])); print('runner is fresh for', Path(sys.argv[1]).name)" "$t" "$RUNNER"
done
echo "runner ready"
