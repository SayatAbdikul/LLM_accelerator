#!/bin/sh
# Build an isolated comparison runner. No production source file is patched.
set -eu

if [ "$#" -ne 1 ]; then
    echo "usage: sh active_build.sh /absolute/path/to/new/workdir" >&2
    exit 2
fi
case "$1" in
    /*) work=$1 ;;
    *) echo "Use an absolute output path outside the checkout." >&2; exit 2 ;;
esac
root=$(CDPATH= cd "$(dirname "$0")/../.." && pwd)
cd "$root"
export PYTHONDONTWRITEBYTECODE=1
"${PYTHON:-python3}" -B experiments/attention/run.py prepare "$work"
export TMPDIR="$work/scratch"
make -j1 -C "$work/scratch/src/rtl/verilator" BUILD_DIR="$work/build" \
    DRAM_SIZE_124M=16777216 VERILATOR="verilator -GGEMV_ENABLE=\"1'b1\"" run_program_synth
printf '%s\n' "$work/build/run_program_synth/Vtaccel_top"
