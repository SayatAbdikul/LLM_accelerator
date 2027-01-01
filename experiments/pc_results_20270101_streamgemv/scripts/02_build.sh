#!/bin/bash
# The one 1 GiB runner used by every hardware run here, built fresh from the commit under test: GCC, the vector
# unit and the streaming unit both set explicitly, assertions (the Makefile's run_program_synth target compiles
# taccel_sva.sv and passes --assert), fetch buffer, synthesizable helper and SFU.
set -euo pipefail
source "$(dirname "$0")/env.sh"
B="$SCRATCH/build"; test ! -e "$B"
cd "$SRC"; test "$(git rev-parse HEAD)" = "$REV"; test -z "$(git status --porcelain)"
make -C rtl/verilator -j1 BUILD_DIR="$B" DRAM_SIZE_124M=1073741824 \
    VERILATOR="verilator -GGEMV_ENABLE=\"1'b1\" -GSTREAM_GEMV_ENABLE=\"1'b1\"" run_program_synth
M="$B/run_program_synth/Vtaccel_top__verFiles.dat"
test -x "$RUNNER"; test -f "$M"
C=$(grep '^C "' "$M")
{
echo "runner sha256: $(sha256sum "$RUNNER" | cut -d' ' -f1)"
echo "runner bytes: $(stat -c %s "$RUNNER")"
echo "verilator: $(verilator --version)"
echo "g++: $(g++ --version | head -1)"
echo "verilator arguments: $(echo "$C" | sed 's/^C "//; s/"$//' | tr ' ' '\n' | grep -- '^-G\|^-D\|^+define\|^--x-\|^-O\|^--threads\|^--assert\|^--timing\|^-CFLAGS\|^--top-module' | tr '\n' ' ')"
echo "assertion file compiled in: $(grep -c 'assertions/taccel_sva.sv' "$M") reference(s) in the build's file list"
echo "assertion properties in that file: $(grep -c 'assert property' rtl/common/src/assertions/taccel_sva.sv)"
echo "streaming assertions in that file: $(grep -o 'a_stream_launch\|a_stream_owner\|a_stream_data' rtl/common/src/assertions/taccel_sva.sv | sort -u | tr '\n' ' ')"
echo "vector and key prefetch assertions in that file: $(grep -o 'a_gemv_launch\|a_key_prefetch_write\|a_key_prefetch\b\|a_vector_key_read\|a_gemv_exclusive' rtl/common/src/assertions/taccel_sva.sv | sort -u | tr '\n' ' ')"
echo "build tree bytes: $(du -sb "$B" | cut -f1)"
} | tee "$PKG/setup/runner.txt"
grep -q -- '--assert' <<<"$C"; grep -q 'assertions/taccel_sva.sv' "$M"
grep -q "GGEMV_ENABLE=1'b1" <<<"$C"; grep -q "GSTREAM_GEMV_ENABLE=1'b1" <<<"$C"; grep -q 'GDRAM_SIZE=1073741824' <<<"$C"
test -z "$(git status --porcelain)"
PYTHONPATH="$SRC/software" "$PYTHON" -B -c "
import sys; from pathlib import Path
from tools.benchmark_support import check_runner_freshness
check_runner_freshness(Path(sys.argv[1]), Path(sys.argv[2])); print('runner is fresh for the worktree')" "$SRC" "$RUNNER"
echo "runner ready"
