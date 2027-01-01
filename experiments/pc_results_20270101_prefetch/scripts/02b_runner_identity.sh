#!/bin/bash
# Writes setup/runner.txt again from the existing build.  The first version of 02_build.sh printed the Verilator
# arguments without the first one (the explicit vector-unit parameter follows the opening quote of the recorded
# command, so the filter missed it); the build itself is not repeated and the runner is unchanged.
set -euo pipefail
source "$(dirname "$0")/env.sh"
B="$SCRATCH/build"; M="$B/run_program_synth/Vtaccel_top__verFiles.dat"; cd "$SRC"
mv "$PKG/setup/runner.txt" "$PKG/setup/runner.first_listing.txt"
{
echo "runner sha256: $(sha256sum "$RUNNER" | cut -d' ' -f1)"
echo "runner bytes: $(stat -c %s "$RUNNER")"
echo "verilator: $(verilator --version)"
echo "g++: $(g++ --version | head -1)"
echo "verilator arguments: $(grep '^C "' "$M" | sed 's/^C "//; s/"$//' | tr ' ' '\n' | grep -- '^-G\|^-D\|^+define\|^--x-\|^-O\|^--threads\|^--assert\|^--timing\|^-CFLAGS\|^--top-module' | tr '\n' ' ')"
echo "assertion file compiled in: $(grep -c 'assertions/taccel_sva.sv' "$M") reference(s) in the build's file list"
echo "assertion properties in that file: $(grep -c 'assert property' rtl/common/src/assertions/taccel_sva.sv)"
echo "key prefetch assertions present: $(grep -o 'a_gemv_launch\|a_key_prefetch_write\|a_key_prefetch\b\|a_vector_key_read\|a_gemv_exclusive' rtl/common/src/assertions/taccel_sva.sv | sort -u | tr '\n' ' ')"
echo "build tree bytes: $(du -sb "$B" | cut -f1)"
} | tee "$PKG/setup/runner.txt"
test "$(head -1 "$PKG/setup/runner.txt")" = "$(head -1 "$PKG/setup/runner.first_listing.txt")"
