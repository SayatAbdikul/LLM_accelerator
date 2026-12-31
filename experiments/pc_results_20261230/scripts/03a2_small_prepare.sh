#!/bin/bash
# Attempt 2 of the section 3 preparation, in a fresh directory. Same steps as 03a_small_prepare.sh; the only change is
# that the pilot preparation finds scripts/patch_shim/patch first on PATH (see section3/attempt1/README.txt).
set -euo pipefail
export SMALL_OUT="${SMALL_OUT:?}"
source "$(dirname "$0")/03_small_env.sh"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
test ! -e "$OUT/build-0" && test ! -e "$OUT/build-1" && test ! -e "$OUT/pilot"
for v in 0 1; do
    make -C rtl/verilator -j1 BUILD_DIR="$OUT/build-$v" DRAM_SIZE_124M=16777216 \
        VERILATOR="verilator -GGEMV_ENABLE=\"1'b$v\"" run_program_synth
done
PATH="$PKG/scripts/patch_shim:$PATH" sh "$E/active_build.sh" "$OUT/pilot"
( cd "$OUT/pilot/scratch/src" && for f in $(grep '^+++ b/' "$SCRATCH/current/experiments/attention/pilot.patch" | cut -c7-); do
      diff -u "$SCRATCH/current/$f" "$f" || true; done ) > "$OUT/pilot/applied.diff"
# the applied change must consist of exactly the patch's added and removed lines
diff <(grep '^[-+]' "$SCRATCH/current/experiments/attention/pilot.patch" | grep -v '^--- \|^+++ ') \
     <(grep '^[-+]' "$OUT/pilot/applied.diff" | grep -v '^--- \|^+++ ')
find "$OUT/pilot" -name '*.rej' -o -name '*.orig' | grep . && exit 1
for r in "$OFF" "$ON" "$ACTIVE"; do test -x "$r"; sha256sum "$r"; done
"$PYTHON" -B -m pytest -v -rs -p no:cacheprovider "$E" experiments/cost \
    software/tests/test_modern_{decoder,frontend,isa,rows,integration}.py \
    software/tests/test_vector_{compiler,isa,integration}.py
"$PYTHON" "$E/history.py" "$HISTORY"
"$PYTHON" "$E/matrix_check.py" "$HISTORY" "$OUT/software"
test -z "$(git status --porcelain)"
echo "prepare done"
