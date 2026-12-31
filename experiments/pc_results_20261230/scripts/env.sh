# Shared environment for every stage script. Source it; do not execute it.
export REPO="${TACCEL_REPO:?path of the repository checkout}"
export SCRATCH="${TACCEL_SCRATCH:?scratch directory for worktrees, builds and runs}"
export PKG="${TACCEL_PKG:?results package directory, a writable copy of this folder outside the repository}"
export PYTHON="${TACCEL_PYTHON:?Python interpreter with numpy and torch}"
# TACCEL_TMPDIR gives a job its own temporary directory when several jobs run at once
export TMPDIR="${TACCEL_TMPDIR:-$SCRATCH/tmp}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export STOCK_REV=66c599e4c689d90e04de6a370e88ff7a36bf7c58
export CURRENT_REV=71e8bf0732335ce825c149748fe2af4c5ba78b12
D=software/tests/fixtures/generated
: "${SCRATCH:?}" "${PYTHON:?}"
mkdir -p "$TMPDIR"
