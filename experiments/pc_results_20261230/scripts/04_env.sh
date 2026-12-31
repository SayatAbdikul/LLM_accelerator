# Section 4 shell state. Source it; do not execute it.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export S4="$SCRATCH/s4"
export S4_PILOT="$S4/pilot"                 # experiments/attention/run.py prepare output (disposable patched copy)
export PILOT_SRC="$S4_PILOT/scratch/src"
export STOCK_SRC="$SCRATCH/current"
mkdir -p "$S4/tmp"
export TMPDIR="$S4/tmp"
export FIX="$STOCK_SRC/software/tests/fixtures/generated"
export RUN16_OFF="$SCRATCH/small2/build-0/run_program_synth/Vtaccel_top"   # section 3's 16 MiB matched runners
export RUN16_ON="$SCRATCH/small2/build-1/run_program_synth/Vtaccel_top"
export RUN16_PILOT="$S4_PILOT/build16/run_program_synth/Vtaccel_top"
export RUN1G_OFF="$S4/build-0/run_program_synth/Vtaccel_top"               # 1 GiB runners for GPT-2 124M
export RUN1G_ON="$S4/build-1/run_program_synth/Vtaccel_top"
export RUN1G_PILOT="$S4_PILOT/build1g/run_program_synth/Vtaccel_top"
# s4 <stock|pilot> <command> [options]: run the driver with the chosen source tree first on PYTHONPATH.
# S4_CPU=N pins it to one CPU (jobs started through sup.py are already pinned).
s4() {
    local tree=$1 root; shift
    if [ "$tree" = pilot ]; then root="$PILOT_SRC"; else root="$STOCK_SRC"; fi
    ( cd "$STOCK_SRC" && PYTHONPATH="$root/software:$STOCK_SRC/experiments/attention" \
        ${S4_CPU:+taskset -c "$S4_CPU"} "$PYTHON" -B "$PKG/section4/driver/s4.py" "$@" --stock-src "$STOCK_SRC" --pilot-src "$PILOT_SRC" \
        --fixtures "$FIX" --streams "$PKG/section4/streams.json" )
}
tree_of() { case "$1" in array|vector) echo stock ;; *) echo pilot ;; esac; }
