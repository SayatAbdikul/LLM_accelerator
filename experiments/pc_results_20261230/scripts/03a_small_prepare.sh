#!/bin/bash
# Build the three 16 MiB runners (array, vector, isolated active-row pilot), run the README's tests,
# generate the histories with the default list of lengths and run the software matrix check.
set -euo pipefail
source "$(dirname "$0")/03_small_env.sh"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
for v in 0 1; do
    make -C rtl/verilator -j1 BUILD_DIR="$OUT/build-$v" DRAM_SIZE_124M=16777216 \
        VERILATOR="verilator -GGEMV_ENABLE=\"1'b$v\"" run_program_synth
done
sh "$E/active_build.sh" "$OUT/pilot"
for r in "$OFF" "$ON" "$ACTIVE"; do test -x "$r"; sha256sum "$r"; ls "$(dirname "$r")"/*__verFiles.dat; done
"$PYTHON" -B -m pytest -v -rs -p no:cacheprovider "$E" experiments/cost \
    software/tests/test_modern_{decoder,frontend,isa,rows,integration}.py \
    software/tests/test_vector_{compiler,isa,integration}.py
"$PYTHON" "$E/history.py" "$HISTORY"
"$PYTHON" "$E/matrix_check.py" "$HISTORY" "$OUT/software"
test -z "$(git status --porcelain)"
echo "prepare done"
