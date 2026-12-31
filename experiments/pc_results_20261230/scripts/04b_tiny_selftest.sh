#!/bin/bash
# Section 4, small case first: (1) the attention experiment's own controller test, hardware build and 41+2 steps in
# the patched copy; (2) the local driver s4.py on the same small model, without relocation, which must reproduce
# that experiment's programs, outputs, cycles and counters; (3) a relocated pass with the cross-schedule checks;
# (4) a negative control: a row-limited program on a runner without the pilot change must be rejected.
set -euo pipefail
source "$(dirname "$0")/04_env.sh"
cd "$STOCK_SRC"
test "$(git rev-parse HEAD)" = "$CURRENT_REV"
run=experiments/attention/run.py
echo "=== attention experiment: controller (48 cases; head geometry 12 x 64, keys 256/512/528/768) ==="
"$PYTHON" -B "$run" controller "$S4_PILOT"
echo "controller cases: $(grep -c '^seed=' "$S4_PILOT/results/controller.txt" || true)"
grep -E 'N=512( |$)|N=512,' "$S4_PILOT/results/controller.txt" | head -4 || true
echo "=== attention experiment: 16 MiB runner, all steps, check ==="
"$PYTHON" -B "$run" build "$S4_PILOT"
"$PYTHON" -B "$run" all "$S4_PILOT"
"$PYTHON" -B "$run" check "$S4_PILOT"
echo "=== explicit-parameter 16 MiB pilot runner for the driver ==="
test ! -e "$S4_PILOT/build16"
make -j1 -C "$PILOT_SRC/rtl/verilator" BUILD_DIR="$S4_PILOT/build16" DRAM_SIZE_124M=16777216 \
    VERILATOR="verilator -GGEMV_ENABLE=\"1'b1\"" run_program_synth
sha256sum "$RUN16_PILOT" "$PILOT_SRC/rtl/verilator/build/run_program_synth/Vtaccel_top" "$RUN16_OFF" "$RUN16_ON"
runner_of() { case "$1" in array) echo "$RUN16_OFF" ;; vector) echo "$RUN16_ON" ;; *) echo "$RUN16_PILOT" ;; esac; }
W="$S4/tiny"
echo "=== driver, no relocation (programs identical to the attention experiment's) ==="
for v in separate_full separate_live packed_full packed_live separate_skip_zero_full separate_skip_zero_live \
         stock_full packed_trim array vector; do
    for blk in 0 1; do
        s4 "$(tree_of $v)" run --work "$W" --model tiny --batch 16 --variant "$v" --block "$blk" \
            --runner "$(runner_of $v)" --no-relocate --max-cycles 6000000 --min-free-gib 2
    done
done
for v in stock_full array vector; do
    for blk in 0 1; do
        s4 "$(tree_of $v)" run --work "$W" --model tiny --batch 1 --variant "$v" --block "$blk" \
            --runner "$(runner_of $v)" --no-relocate --max-cycles 6000000 --min-free-gib 2
    done
done
"$PYTHON" -B "$PKG/section4/driver/tiny_compare.py" "$W" "$S4_PILOT" --hardware
s4 stock summary --work "$W" --model tiny --out "$W/summary"
echo "=== driver, relocated to one data address per batch size ==="
R="$S4/tiny_reloc"; test ! -e "$R"; mkdir -p "$R"; cp -r "$W/plan" "$W/ref_b1" "$W/ref_b16" "$R/"
for v in separate_full separate_live packed_full packed_live stock_full packed_trim array vector; do
    s4 "$(tree_of $v)" run --work "$R" --model tiny --batch 16 --variant "$v" --block 1 \
        --runner "$(runner_of $v)" --max-cycles 6000000 --min-free-gib 2
done
for v in array vector; do
    s4 "$(tree_of $v)" run --work "$R" --model tiny --batch 1 --variant "$v" --block 1 \
        --runner "$(runner_of $v)" --max-cycles 6000000 --min-free-gib 2
done
s4 stock summary --work "$R" --model tiny --out "$R/summary"
echo "=== negative control: row-limited program on the vector-capable runner without the pilot change ==="
if s4 pilot run --work "$R" --model tiny --batch 16 --variant packed_live --block 0 --runner "$RUN16_ON" \
        --runner-role on --max-cycles 6000000 --min-free-gib 2 > "$R/negative_control.log" 2>&1; then
    echo "NEGATIVE CONTROL NOT DETECTED"; exit 1
fi
grep -c 'CHECK FAILED' "$R/negative_control.log"; grep 'CHECK FAILED' "$R/negative_control.log" | tail -1 | cut -c1-300
test -z "$(git status --porcelain)"
echo "tiny self-test done"
