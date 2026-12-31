#!/bin/bash
# The rest of the task's command block, from the root of the patched tree, with the existing CPU Python environment
# first on PATH (the block calls `python`).
set -eu
source "$(dirname "$0")/env.sh"
export PATH="$(dirname "$PYTHON"):$PATH"
cd "$PATCHED"
test "$(git rev-parse HEAD)" = c4eb083b782fca8ddf11956154328b18c407e8ca
test -f software/taccel/compiler/variable_attention.py
export PYTHONPATH="$PWD/software:$PWD/experiments/attention:$PWD/experiments/cost:$PWD/experiments/evaluation"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python --version
python -B software/tools/check_reference_manifest.py
python -B -m pytest -q -p no:cacheprovider software/tests/test_variable_attention.py software/tests/test_optimization_matrix.py
