#!/bin/bash
# The commit's own checks against the simulators built here: the streaming tests (exact products at seven shapes
# and three read intervals, faults, a disabled build, synthetic GPT-2, Llama and Qwen2 decoders, the fixed-address
# comparisons at two memory speeds), the vector and key-prefetch RTL tests, the compiler tests, the decode-unit
# bench, the frozen-reference manifest, and the assertion checker's own scenarios with its canary (a separate
# small bench of the same assertion file, built with the same Verilator and --assert: the canary must stop the run).
set -uo pipefail
source "$(dirname "$0")/env.sh"
cd "$SRC"
export PYTHONPATH="$SRC/software" PYTHONDONTWRITEBYTECODE=1
export TACCEL_VECTOR_RUNNER="$RUNNER" TACCEL_STREAM_RUNNER="$RUNNER" TACCEL_NO_STREAM_RUNNER="$RUNNER_OFF"
"$PYTHON" -B software/tools/check_reference_manifest.py; echo "manifest exit $?"
"$PYTHON" -B -m pytest -p no:cacheprovider -q -rs -s \
    software/tests/test_stream_gemv.py 2>&1 | grep -v "^$" | tail -25
echo "pytest (streaming) exit ${PIPESTATUS[0]}"
"$PYTHON" -B -m pytest -p no:cacheprovider -q -rs \
    software/tests/test_vector_integration.py software/tests/test_vector_compiler.py \
    software/tests/test_variable_attention.py software/tests/test_optimization_matrix.py \
    software/tests/test_verification_contracts.py 2>&1 | tail -15
echo "pytest (vector, compiler, contracts) exit ${PIPESTATUS[0]}"
FILTER="^make\|^g++\|^ar \|^ranlib\|^ccache\|^echo\|^rm \|^/usr\|^verilator\|^python3\|^perl\|^cp \|^- V e r\|^%Warning\|^ \|^$"
make -C rtl/verilator -j1 BUILD_DIR="$SCRATCH/build" test_decode 2>&1 | grep -v "$FILTER" | tail -12
echo "decode bench exit ${PIPESTATUS[0]}"
make -C rtl/verilator -j1 BUILD_DIR="$SCRATCH/build" test_sva_scenarios 2>&1 | grep -v "$FILTER" | tail -40
echo "sva scenarios exit ${PIPESTATUS[0]}"
git -C "$SRC" status --porcelain --untracked-files=all | sed 's/^/worktree: /'
echo "worktree entries listed above: $(git -C "$SRC" status --porcelain --untracked-files=all | wc -l)"
