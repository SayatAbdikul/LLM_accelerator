#!/bin/bash
# A second, small simulator without the streaming unit (STREAM_GEMV_ENABLE left at its default 0, 16 MiB of
# simulated DRAM, as in the README).  Used only by the repository's own test of a disabled MATMUL.S
# (test_disabled_stream) and by the check that the baseline schedule needs no streaming hardware.  No GPT-2 124M
# step runs on it.  Deleted with the scratch folder.
set -euo pipefail
source "$(dirname "$0")/env.sh"
B="$SCRATCH/build_off"; test ! -e "$B"
cd "$SRC"; test "$(git rev-parse HEAD)" = "$REV"; test -z "$(git status --porcelain)"
make -C rtl/verilator -j1 BUILD_DIR="$B" DRAM_SIZE_124M=16777216 \
    VERILATOR="verilator -GGEMV_ENABLE=\"1'b1\"" run_program_synth
M="$B/run_program_synth/Vtaccel_top__verFiles.dat"
test -x "$RUNNER_OFF"; test -f "$M"
C=$(grep '^C "' "$M")
{
echo "runner sha256: $(sha256sum "$RUNNER_OFF" | cut -d' ' -f1)"
echo "runner bytes: $(stat -c %s "$RUNNER_OFF")"
echo "verilator arguments: $(echo "$C" | sed 's/^C "//; s/"$//' | tr ' ' '\n' | grep -- '^-G\|^-D\|^+define\|^--x-\|^-O\|^--threads\|^--assert\|^--timing\|^-CFLAGS\|^--top-module' | tr '\n' ' ')"
echo "build tree bytes: $(du -sb "$B" | cut -f1)"
} | tee "$PKG/setup/runner_off.txt"
grep -q -- '--assert' <<<"$C"; ! grep -q 'STREAM_GEMV_ENABLE' <<<"$C"; grep -q 'GDRAM_SIZE=16777216' <<<"$C"
test -z "$(git status --porcelain)"
echo "second runner ready"
