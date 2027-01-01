#!/bin/bash
# The commit's own checks against the simulator built here: the vector and key-prefetch RTL tests (hazard
# interlocks, exact writes, compiled decoders on synthetic weights), the compiler tests of the prefetch schedule,
# the frozen-reference manifest, and the assertion checker's own scenarios with its canary (a separate small bench
# of the same assertion file, built with the same Verilator and --assert: the canary must stop the run).
set -uo pipefail
source "$(dirname "$0")/env.sh"
cd "$SRC"
export PYTHONPATH="$SRC/software" PYTHONDONTWRITEBYTECODE=1 TACCEL_VECTOR_RUNNER="$RUNNER"
"$PYTHON" -B software/tools/check_reference_manifest.py; echo "manifest exit $?"
"$PYTHON" -B -m pytest -p no:cacheprovider -q -rs \
    software/tests/test_vector_integration.py software/tests/test_vector_compiler.py \
    software/tests/test_variable_attention.py software/tests/test_optimization_matrix.py \
    software/tests/test_verification_contracts.py 2>&1 | tail -15
echo "pytest exit ${PIPESTATUS[0]}"
make -C rtl/verilator -j1 BUILD_DIR="$SCRATCH/build" test_sva_scenarios 2>&1 | grep -v "^make\|^g++\|^ar \|^ranlib\|^ccache\|^echo\|^rm \|^/usr\|^verilator\|^python3\|^perl\|^cp \|^- V e r\|^%Warning\|^ \|^$" | tail -40
echo "sva scenarios exit ${PIPESTATUS[0]}"
git -C "$SRC" status --porcelain --untracked-files=all | sed 's/^/worktree: /'
echo "worktree entries listed above: $(git -C "$SRC" status --porcelain --untracked-files=all | wc -l)"
