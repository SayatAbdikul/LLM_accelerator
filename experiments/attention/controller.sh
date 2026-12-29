#!/bin/sh
set -eu
d=$(cd "$(dirname "$0")" && pwd)
s="$d/scratch/src/rtl/common/src"
verilator --cc --exe --build --assert --top-module systolic_controller -j 1 -GSYSTOLIC_ARCH_MODE=1 -I"$s/include" --Mdir "$d/scratch/obj" "$s/include/taccel_pkg.sv" "$s/systolic/systolic_pe.sv" "$s/systolic/systolic_array.sv" "$s/systolic/systolic_controller.sv" "$d/qkt.cpp"
"$d/scratch/obj/Vsystolic_controller" > "$d/results/controller.raw"
grep '^seed=' "$d/results/controller.raw" > "$d/results/controller.txt"
"$PYTHON" "$d/check.py" "$d/results/controller.txt"
