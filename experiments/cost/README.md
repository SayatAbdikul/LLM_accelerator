# Decoder hardware cost experiment

Compare two synthesizable simulator builds with the vector engine disabled and enabled. Use the same 16 MiB external memory address space, chained array, instruction buffer, helper and special function unit (SFU). The vector compiler option selects single-query attention scores. The simulator counts array steps separately from vector cycles. It also counts each enabled 128-bit SRAM port after arbitration, including repeated reads.

## Reproduce the comparison

Use the repository Python environment, Verilator, sv2v, Yosys with ABC, Icarus and OpenSTA. Use an existing SKY130HD cache and the macro views pinned by `rtl/asic/macro_views.json`. No step downloads models, libraries or container images. Run from the repository root. Use a fresh absolute directory outside the checkout for `OUT`. Run jobs serially. Set the free-space reserve for the host and include build directories and temporary files in the storage budget.

```bash
set -eu
: "${OUT:?Set OUT to a new absolute path}"
mkdir "$OUT"
mkdir "$OUT/tmp"
export TMPDIR="$OUT/tmp" PYTHONPATH="$PWD/software:$PWD/experiments/attention"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
lib=rtl/asic/cache/sky130hd
cells="$lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
lef="$lib/sky130_fd_sc_hd_merged.lef"
macro=rtl/asic/cache/sky130_sram/sky130_sram_2kbyte_1rw1r_32x512_8
mlib="${macro}_TT_1p8V_25C.lib"
for v in 0 1; do
    make -C rtl/verilator -j1 BUILD_DIR="$OUT/build-$v" DRAM_SIZE_124M=16777216 \
        VERILATOR="verilator -GGEMV_ENABLE=\"1'b$v\"" run_program_synth
done
off="$OUT/build-0/run_program_synth/Vtaccel_top"
on="$OUT/build-1/run_program_synth/Vtaccel_top"
"$py" experiments/cost/pacing.py "$on" "$OUT/tiles" --array-runner "$off"
"$py" -m unittest discover -s experiments/cost
"$py" -m unittest discover -s rtl/asic/tests
TACCEL_VECTOR_RUNNER="$on" "$py" -m pytest -q -p no:cacheprovider \
    software/tests/test_vector_integration.py software/tests/test_modern_integration.py
make -C rtl/asic BUILD_DIR="$OUT/memory" test-sram-bank
```

`pacing.py` runs 60 matched pairs, including prompt controls. Each decode starts with a software-generated key/value (KV) checkpoint. Each hardware run must match the entire data dump of its own software schedule. Both schedules must match each other on all logits and KV bytes. The shorter GPT-2 decode program changes the default data address. Relocating paired address instructions gives both runs the same addresses. The prefill binaries must be identical. The requested read intervals 1, 2 and 4 are simulator settings. They do not specify achieved bandwidth.

Keep the Verilator `__verFiles.dat` files beside the binaries. The driver checks the explicit parameters. Omitting `--array-runner` measures both schedules on one vector-capable design. That mode is useful for debugging and cannot be used for the hardware cost comparison.

## Map the individual blocks

Continue in the same Bash session. The resource guards sample native process memory and available disk space. They do not enforce a filesystem quota. The control shell retains decoding, arbitration, SRAM routing, fetch and DMA. It excludes the compute engines and the three logical SRAMs. The GEMV shell includes the routing for the vector unit. It excludes the unit itself.

```bash
common=(--liberty "$cells" --cell-lef "$lef" --corner tt_025C_1v80
        --abc-delay-ps 30000 --min-free-gib "${RESERVE_GIB:-8}" --max-rss-gib 2)
for v in 0 1; do
    "$py" rtl/asic/tools/hierarchical_shell.py "${common[@]}" \
        --fetch-buffer 1 --dram-size 16777216 --gemv-enable "$v" --out "$OUT/controlled/$v"
done
maps=()
for b in systolic_pe gemv_controller sfu_decoder_row; do
    "$py" rtl/asic/tools/block_flow.py "${common[@]}" --pdk sky130hd \
        --block "$b" --out "$OUT/logic/$b"
    maps+=("$OUT/logic/$b")
done
for depth in 4096 8192 16384; do
    "$py" rtl/asic/tools/block_flow.py "${common[@]}" --pdk sky130hd \
        --block sram_dp_sky130_banked --sram-depth "$depth" --macro-lef "$macro.lef" \
        --macro-liberty "$mlib" --out "$OUT/memory/$depth"
done
"$py" experiments/cost/sram.py "$OUT/memory" --macro-liberty "$mlib" --out "$OUT/memory/sram.json"
```

## Timing and energy

Use native `sta` or set `ORFS_IMAGE` to an installed linux/amd64 OpenROAD Flow Scripts image with the expected OpenSTA path. The container uses one CPU, up to 1 GiB of memory and a read-only mount with only the current timing inputs. It runs offline. The second period changes timing constraints on the same netlists. It does not remap the circuit.

```bash
sta=()
if test -n "${ORFS_IMAGE:-}"; then sta=(--docker-image "$ORFS_IMAGE"); fi
for period in 30 40; do
    "$py" experiments/cost/logic.py "${sta[@]}" --liberty "$cells" --period-ns "$period" \
        --out "$OUT/sta$period" "${maps[@]}" "$OUT/controlled/0" "$OUT/controlled/1"
done
"$py" experiments/cost/energy.py --sweep "$OUT/tiles/results.json" --logic "$OUT/sta40" \
    --sram "$OUT/memory/sram.json" --out "$OUT/cost.json" \
    --read-pj 10 100 --write-pj 10 100 --external-pj-byte 1 10 100
```

OpenSTA uses ideal clock and input slew, 30% input and output timing budgets, 50 fF output loads and zero wire parasitics. Each shell stub has the original ports and no timing arcs, load or power. The reported setup bound covers internal register paths. Check the worst slack separately for paths that involve ports. Negative slack prevents the energy comparison at that period.

### Interpret the estimates

- Logic area includes 256 copies of an independently mapped processing element, the row sequencer, the selected shell and the bank periphery. Only the enabled design adds the vector unit. The three banks have 224 candidate SRAM macros. The macro area uses physical LEF dimensions. The array wrapper, skew registers, helper, remaining SFU, additional memories, clock tree, placement and wires are outside this subtotal.
- OpenSTA supplies vectorless power at global activities of 0, 0.05, 0.10 and 0.20 transitions per cycle and 50% duty. Active power applies throughout the control run, during array steps and during vector busy cycles. Modern SFU busy time approximates decoder-row activity and includes other operations. GPT-2 leaves the row idle. Every present block pays zero-activity power on its remaining cycles. Engine times can overlap.
- One watt for one nanosecond equals one nanojoule. The model multiplies the active and idle powers by their durations, adds memory costs and divides by the number of new tokens. Each instruction fetch transfers 16 bytes in addition to the DMA byte count. SRAM leakage and both clock pin loads come from the pinned Liberty file. Its clock internal power entries fail to distinguish disabled and enabled states. The separate SRAM access and external byte costs above are illustrative sensitivity inputs. Replace them with characterized values when available.
- The default model assigns zero additional power to omitted logic and memory periphery. Use `--other-mw` to test a shared continuous cost and `--helper-active-mw` for the additional cost of helper cycles. The ideal gating estimate removes only idle vector internal power. It keeps leakage and assumes zero gating overhead. The RTL does not implement this gating.
- Each pair reports the maximum frequency loss that the cycle saving can tolerate. At a common frequency, the break-even average power ratio equals the baseline cycles divided by vector cycles. Positive savings indicate lower estimated energy. These scenarios are conditional comparisons. They cannot establish chip frequency, power or die area.
