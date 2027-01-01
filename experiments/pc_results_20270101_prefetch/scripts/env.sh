# Shared environment for every stage script of this run. Source it; do not execute it.
export REPO="${TACCEL_REPO:?the checkout}"                          # main at fbe1be8 during the run; only fetched
export SCRATCH="${TACCEL_SCRATCH:?a scratch folder}"                # everything reproducible lives here
export PKG="${TACCEL_PKG:?a writable copy of this folder}"          # results; job records and logs are written into it
export ARCHIVE="${TACCEL_ARCHIVE:?the full first results package}"  # read-only
export EARLIER="${TACCEL_EARLIER:?the variable-attention results}"  # read-only; its work folder holds the software history
export PYTHON="${TACCEL_PYTHON:?a Python with NumPy, torch and pytest}"
export REV=8ef7c15b56101f9c243d65c3123f749dc42b63b2                  # the commit under test (origin/main)
export EARLIER_REV=ba01f9538280360bfe42e2590360f2017d0db543          # the tree the earlier validation ran on
export SRC="$SCRATCH/src"                                            # detached worktree at REV, never edited
export SECTION4="$SRC/experiments/pc_results_20261230/section4"      # archived driver, streams and table (tracked)
export WRAPPER="$PKG/wrapper/kp.py" HARNESS="$PKG/wrapper/kp.py"     # sup.py keeps a copy of each version it ran
export VERIFY="$PKG/wrapper/kp_verify.py"
export EXP="$PKG/work"                                               # the experiment's work folder (kept)
export RUNNER="$SCRATCH/build/run_program_synth/Vtaccel_top"
export CKPT="$SCRATCH/gpt2_converted_nanogpt.pt"
export CKPT_SHA256=e30b0d787e3fa85669b8594801f61a03291455cade9899aa89131c24e6fc5fb8
# Already on disk from earlier runs of this project and counted against the limit (allocated bytes, `du -s -B1`;
# host/prior_bytes.txt): first package 49,917,952 + section 5 package 11,104,256 + simulator-test package
# 9,871,360 + variable-attention validation 2,450,235,392 + ignored files in the checkout 6,078,464.
export PRIOR_BYTES=2527207424
export PATH="${TACCEL_OSS_CAD_SUITE:?the oss-cad-suite folder}/bin:$PATH"   # Verilator 5.037, as in the earlier runs
export TMPDIR="$SCRATCH/tmp" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
D=software/tests/fixtures/generated
: "${SCRATCH:?}" "${PYTHON:?}"
mkdir -p "$TMPDIR"
export LOCAL_MAIN=fbe1be8a1d9c6f5fb874302a08d40b8cb0c41cc6     # local main before and after this run (origin/main was only fetched)
