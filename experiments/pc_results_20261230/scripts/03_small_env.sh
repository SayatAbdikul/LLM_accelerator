# Section 3 shell state, from experiments/evaluation/README.md "Prepare the runners" with the task's adjustments.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$SCRATCH/current"
# attempt 1 used $SCRATCH/small; later attempts set SMALL_OUT to a fresh directory
export OUT="${SMALL_OUT:-$SCRATCH/small}"
mkdir -p "$OUT/tmp"
export TMPDIR="$OUT/tmp" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/software:$PWD/experiments/attention:$PWD/experiments/cost:$PWD/experiments/evaluation"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
E=experiments/evaluation
export OFF="$OUT/build-0/run_program_synth/Vtaccel_top"
export ON="$OUT/build-1/run_program_synth/Vtaccel_top"
export ACTIVE="$OUT/pilot/build/run_program_synth/Vtaccel_top"
export HISTORY="$OUT/history"
export TACCEL_VECTOR_RUNNER="$ON"
