# Shared environment for every stage script of this run. Source it; do not execute it.
export REPO="${TACCEL_REPO:?the checkout}"                          # main, pulled to REV
export SCRATCH="${TACCEL_SCRATCH:?a scratch folder}"                # everything reproducible lives here
export PKG="${TACCEL_PKG:?a writable copy of this folder}"          # results; job records and logs are written into it
export ARCHIVE="${TACCEL_ARCHIVE:?the full first results package}"  # read-only
export VARATTN="${TACCEL_VARATTN:?the variable-attention results}"  # read-only; its kept program image is replayed
export EARLIER="${TACCEL_EARLIER:?the key-prefetch results}"        # read-only
export PYTHON="${TACCEL_PYTHON:?a Python with NumPy, torch and pytest}"
export REV=203624555681af3b836f47e746e970bc85166847                  # the commit under test (origin/main)
export EARLIER_REV=8ef7c15b56101f9c243d65c3123f749dc42b63b2          # the tree the key-prefetch validation ran on
export SRC="$SCRATCH/src"                                            # detached worktree at REV, never edited
export SECTION4="$SRC/experiments/pc_results_20261230/section4"      # archived driver, streams and table (tracked)
export WRAPPER="$PKG/wrapper/sg.py" HARNESS="$PKG/wrapper/sg.py"     # sup.py keeps a copy of each version it ran
export VERIFY="$PKG/wrapper/sg_verify.py"
export EXP="$PKG/work"                                               # work folder, one cycle per read beat (kept)
export EXP4="$PKG/work_i4"                                           # work folder, four cycles per read beat (kept)
export RUNNER="$SCRATCH/build/run_program_synth/Vtaccel_top"         # GEMV_ENABLE=1, STREAM_GEMV_ENABLE=1, 1 GiB
export RUNNER_OFF="$SCRATCH/build_off/run_program_synth/Vtaccel_top" # STREAM_GEMV_ENABLE=0, 16 MiB, repository tests only
export CKPT="$SCRATCH/gpt2_converted_nanogpt.pt"
export CKPT_SHA256=e30b0d787e3fa85669b8594801f61a03291455cade9899aa89131c24e6fc5fb8
# Already on disk from earlier runs of this project and counted against the limit (allocated bytes, `du -s -B1`,
# remeasured before this run started; host/prior_bytes.txt): first package 49,917,952 + section 5 package
# 11,104,256 + simulator-test package 9,871,360 + variable-attention validation 2,450,235,392 + key-prefetch
# validation 1,112,788,992 + ignored files in the checkout 6,078,464.
export PRIOR_BYTES=3639996416
export PATH="${TACCEL_OSS_CAD_SUITE:?the oss-cad-suite folder}/bin:$PATH"   # Verilator 5.037, as in the earlier runs
export TMPDIR="$SCRATCH/tmp" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
D=software/tests/fixtures/generated
: "${SCRATCH:?}" "${PYTHON:?}"
mkdir -p "$TMPDIR"
export LOCAL_MAIN=203624555681af3b836f47e746e970bc85166847     # local main, pulled to origin/main before this run
