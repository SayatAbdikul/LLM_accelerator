# Shared environment for every stage script of this run. Source it; do not execute it.
export REPO="${TACCEL_REPO:?the checkout}"                          # main at c4eb083 during the run; never changed
export SCRATCH="${TACCEL_SCRATCH:?a scratch folder}"                # everything reproducible lives here
export PKG="${TACCEL_PKG:?a writable copy of this folder}"          # results; job records and logs are written into it
export ARCHIVE="${TACCEL_ARCHIVE:?the full first results package}"  # read-only; its section4/records are compared
export PREVIOUS="${TACCEL_PREVIOUS:?the simulator-test package}"    # read-only
export PYTHON="${TACCEL_PYTHON:?a Python with NumPy, torch and pytest}"
export REV=c4eb083b782fca8ddf11956154328b18c407e8ca                  # both worktrees
export SIM_REV=400229d47ad66e9bd8ab3bacc0e9825cee5d089a              # same tracked rtl/ and software/ as REV
export UPSTREAM=ba01f9538280360bfe42e2590360f2017d0db543             # origin/main: the optimization as committed
export PINNED="$SCRATCH/pinned" PATCHED="$SCRATCH/patched"           # detached worktrees: clean, and REV + patch
export PATCH="$SCRATCH/patch/variable-attention.patch"
export PATCH_PIN=2ac7a9670ee6237d854a29dbf6f9edffed7ecdfd3fadd2d1ddca91b91d43f6c3
export SECTION4="$PATCHED/experiments/pc_results_20261230/section4"  # archived driver, streams and table (tracked)
export WRAPPER="$PKG/wrapper/va.py" HARNESS="$PKG/wrapper/va.py"     # sup.py keeps a copy of each version it ran
export VERIFY="$PKG/wrapper/va_verify.py"
export PINWORK="$SCRATCH/pinwork" EXP="$SCRATCH/exp"                 # pinned software checks / patched experiment
export RUNNER="$SCRATCH/build/run_program_synth/Vtaccel_top"
export CKPT="$SCRATCH/gpt2_converted_nanogpt.pt"
export CKPT_SHA256=e30b0d787e3fa85669b8594801f61a03291455cade9899aa89131c24e6fc5fb8
# Already on disk from earlier runs of this project and counted against the limit: first package 49,917,952 +
# section 5 package 11,104,256 + older ignored files in the checkout 5,617,730 + simulator-test package 9,871,360
# (allocated bytes, as `du -s -B1` counts them; the first package is 49,917,952 that way).
export PRIOR_BYTES=76511298
export PATH="${TACCEL_OSS_CAD_SUITE:?the oss-cad-suite folder}/bin:$PATH"   # Verilator 5.037, as in the earlier runs
export TMPDIR="$SCRATCH/tmp" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
D=software/tests/fixtures/generated
: "${SCRATCH:?}" "${PYTHON:?}"
mkdir -p "$TMPDIR"
