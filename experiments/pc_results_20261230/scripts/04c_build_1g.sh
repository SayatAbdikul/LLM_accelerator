#!/bin/bash
# Section 4: matched 1 GiB runners per experiments/cost/README.md (vector unit off / on) from the unpatched tree,
# plus one 1 GiB runner from the patched pilot copy with the same explicit parameter (vector unit present).
# One Make worker. run_program_synth keeps the fetch buffer and both synthesizable datapaths (checked per run
# from the runner's reported configuration).
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
cd "$STOCK_SRC"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
test ! -e "$S4/build-0" && test ! -e "$S4/build-1" && test ! -e "$S4_PILOT/build1g"
for v in 0 1; do
    make -C rtl/verilator -j1 BUILD_DIR="$S4/build-$v" DRAM_SIZE_124M=1073741824 \
        VERILATOR="verilator -GGEMV_ENABLE=\"1'b$v\"" run_program_synth
done
make -C "$PILOT_SRC/rtl/verilator" -j1 BUILD_DIR="$S4_PILOT/build1g" DRAM_SIZE_124M=1073741824 \
    VERILATOR="verilator -GGEMV_ENABLE=\"1'b1\"" run_program_synth
for r in "$RUN1G_OFF" "$RUN1G_ON" "$RUN1G_PILOT"; do
    test -x "$r"; sha256sum "$r"
    grep '^C "' "$(dirname "$r")/Vtaccel_top__verFiles.dat" | tr ' ' '\n' | grep -- '^-G\|^-D\|^--x-\|^-O\|^--threads' | tr '\n' ' '; echo
done
du -sb "$S4/build-0" "$S4/build-1" "$S4_PILOT/build1g"
test -z "$(git status --porcelain)"
echo "1 GiB runners ready"
