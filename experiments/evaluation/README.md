# Decode experiments on small synthetic models

Compare four ways to run the same decoder on the integrated simulator. Use the same data, cache, clock assumption and memory pacing within a group. The models have two layers, four attention heads of width 16 and synthetic weights. Llama and Qwen2 use two key/value heads. These tests measure schedules and numerical behavior. They cannot establish accuracy or performance on trained checkpoints.

| Mode | Array work | Single-query attention scores |
|---|---|---|
| array | All rows | Array |
| vector | All rows | Vector engine where supported |
| active | Experimental row limit | Array |
| combined | Experimental row limit | Vector engine where supported |

The compiler uses the vector unit for the query-key product only. It falls back above 960 live keys. The pilot changes how many rows the array loads, flushes and writes. Its programs use an experimental instruction field. Run them only with the isolated pilot build. The production RTL and instruction definitions stay unchanged.

For the modern models, the pilot marks every eligible single-row array product, including projections. GPT-2 batch 1 uses the same policy. At GPT-2 batches 16 and 32, the pilot limits the packed score products to four live rows and shortens the query clear. Vector scheduling replaces those products. There is no separate combined measurement in that case.

## Prepare the runners

Use Bash from the repository root. Use the existing Python environment with NumPy and pytest, Verilator and Make. Set `OUT` to a fresh, absolute directory outside the checkout. Use bounded scratch space. Account for temporary files and compiled binaries across hosts. Each simulator job deletes its raw dumps after checking them. The free-space checks do not impose a quota.

```bash
set -eu
: "${OUT:?Set OUT to a new absolute path}"
mkdir -p "$OUT/tmp"
export TMPDIR="$OUT/tmp" PYTHON="$PWD/.venv/bin/python" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/software:$PWD/experiments/attention:$PWD/experiments/cost:$PWD/experiments/evaluation"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
E=experiments/evaluation
for v in 0 1; do
    make -C rtl/verilator -j1 BUILD_DIR="$OUT/build-$v" DRAM_SIZE_124M=16777216 \
        VERILATOR="verilator -GGEMV_ENABLE=\"1'b$v\"" run_program_synth
done
sh "$E/active_build.sh" "$OUT/pilot"
export OFF="$OUT/build-0/run_program_synth/Vtaccel_top"
export ON="$OUT/build-1/run_program_synth/Vtaccel_top"
export ACTIVE="$OUT/pilot/build/run_program_synth/Vtaccel_top"
export HISTORY="$OUT/history"
export TACCEL_VECTOR_RUNNER="$ON"
"$PYTHON" -B -m pytest -q -p no:cacheprovider "$E" experiments/cost \
    software/tests/test_modern_{decoder,frontend,isa,rows,integration}.py \
    software/tests/test_vector_{compiler,isa,integration}.py
```

Keep the Verilator metadata next to each executable. Existing identical builds can be reused. See [the cost experiments](../cost/README.md) for library, block timing and SRAM inputs.

## Variable-length GPT-2 attention

Use `CompilerOptions(qkt_vector=True, variable_attention=True)` with the vector runner.
The default stays fixed. The compiler records a `variable_attention` event in the
decode metrics. Check `enabled` there. A mixed array and vector schedule or a
missing causal mask keeps the full schedule.

Compile once with `smoke_decode_steps=capacity - 1`. Use `HostRunner` or
`BundlePatcher` for each step. All streams in a batch use the same position.
At position 16, the query sees 17 keys. The host selects two 16-key tiles and
masks the last 15 keys. It resizes the key and value reads, score calculation,
score scales, probability quantization and value product. A partial last tile
never reads past the allocated cache. Prefill, cache addresses, instructions
per step and the instruction set stay the same. The masked softmax keeps its
full width to preserve the reference summation order.

The following small comparison needs only the 16 MiB vector runner. Each pair
uses identical weights, tokens and software-generated cache history. Both hardware
outputs must match their software references. The logits and the complete cache
must agree across schedules. The script deletes temporary dumps after each run
and saves counters and hashes in `results.json`.

```bash
"$PYTHON" -m pytest -q -p no:cacheprovider software/tests/test_variable_attention.py \
    software/tests/test_vector_integration.py
"$PYTHON" "$E/live_keys.py" --vector "$ON" --out "$OUT/live-1" \
    --capacity 512 --batch 1 --keys 1 2 16 17 64 256 512
"$PYTHON" "$E/live_keys.py" --vector "$ON" --out "$OUT/live-16" \
    --capacity 512 --batch 16 --keys 64 512
"$PYTHON" "$E/live_keys.py" --vector "$ON" --out "$OUT/live-32" \
    --capacity 512 --batch 32 --keys 64
```

## Key prefetch

Enable `CompilerOptions(qkt_vector=True, key_prefetch=True)` for packed GPT-2
decode at batch 16 or 32. It works with fixed and variable attention. Each
group loads its first key matrix as usual. During vector scoring, the next
head's keys load into a second WBUF slot. Both operations finish before the
next query. The slots alternate and occupy twice the compiled key matrix
size. A 512-key window with 64-byte keys uses two 32 KiB slots.

Single-head groups and groups without enough contiguous WBUF space keep
the serial schedule. Check the `key_prefetch` events in the compiler metrics.
The option defaults to off. The same program runs safely on a serial vector
controller. No instruction encoding changes.

Use the 16 MiB vector runner above with assertions enabled. Compare variable
attention against the same schedule with prefetch enabled. Both cases use
the same history, data layout and runner.

```bash
"$PYTHON" "$E/live_keys.py" --vector "$ON" --out "$OUT/prefetch" \
    --capacity 512 --batch 16 --keys 64 512 --compare-prefetch
```

The comparison checks all logical outputs, the complete cache and the
software reference for each program. The two runs must have the same DMA
traffic, SRAM access counts, instruction count and compute work.
`vector_dma_overlap_cycles` counts cycles when both units are busy.
The runner omits the field when it is zero. Use the difference in total
cycles to measure the benefit. For slower memory repeat with `--interval 4`
and a new output directory.

## Prepare and check histories

```bash
"$PYTHON" "$E/history.py" "$HISTORY"
"$PYTHON" "$E/history.py" "$HISTORY" --families llama --keys 560 561
"$PYTHON" "$E/matrix_check.py" "$HISTORY" "$OUT/software"
"$PYTHON" "$E/check_rounding.py" "$OFF" "$HISTORY" "$OUT/rounding.json"
"$PYTHON" "$E/check_long_rounding.py" --all "$OFF" "$HISTORY" \
    "$OUT/software/results.json" "$OUT/long-all.json"
```

The modern checkpoints reserve 1,024 positions. Each run uses a shared software prefix through length N−2. A distinct penultimate token changes the cache per stream. Hardware receives the cache and executes the final token at N live positions. The modern decoder runs streams serially. Its batch size describes independent cache slots, without parallel execution. The dense FP32 check compares only the final synthetic token at batch 1.

The default simulator uses a NumPy reduction for masked softmax. The optional companion reproduces the RTL exponential stages and serial FP32 accumulation for a single causal row. Preserve all reported differences from the default. Use `--row-reference` to require full output equality with the companion. The snapshot checks reproduce specific differences observed with NumPy 2.2.6. Other numerical libraries may give different rounding. Treat a missing reproducer as a reason to inspect the input and reference versions.

## Run the comparisons

Each command creates a separate directory. Use the same runners for a comparison. The following set covers all batches at 128 keys, lengths at batch 1, a prompt control and selected memory settings. It takes appreciable CPU time. Run one job at a time.

```bash
runners=(--array "$OFF" --vector "$ON" --active "$ACTIVE")
modern_eval() {
    local name=$1
    shift
    "$PYTHON" "$E/modern.py" "${runners[@]}" --history "$HISTORY" --out "$OUT/modern/$name" "$@"
}
modern_eval lengths --keys 128 256 512 960 961 1024 --batches 1
modern_eval crossing --families llama --keys 560 561 --batches 1 --row-reference
modern_eval streams --keys 128 --batches 2 4 8 16 32 --row-reference
modern_eval slow --families llama --keys 128 512 --batches 1 --intervals 4 --row-reference
modern_eval prompts --prefill --keys 16 --batches 1
"$PYTHON" "$E/gpt.py" "${runners[@]}" --out "$OUT/gpt/single" --batches 1 --keys 128 256 512
"$PYTHON" "$E/gpt.py" "${runners[@]}" --out "$OUT/gpt/b16" --batches 16 --keys 128 256 512
"$PYTHON" "$E/gpt.py" "${runners[@]}" --out "$OUT/gpt/b32" --batches 32 --keys 128
```

The GPT-2 generator uses 16-token prefill chunks and single steps for the remaining history. It extends the positional embeddings with seeded values. Each context reserves its own compiled window. Batches 2, 4 and 8 and a 1,024-key window need compiler changes. The modern decoder rejects capacity above 1,024. Additional RAM alone cannot enable these cases.

## Aggregate and extend

```bash
"$PYTHON" "$E/report.py" --out "$OUT/report" --software "$OUT/software/results.json" \
    "$OUT"/modern/*/results.json "$OUT"/gpt/*/results.json
"$PYTHON" "$E/remaining.py" "$OUT/report/report.json" > "$OUT/remaining.sh"
```

Inspect the generated shell file before launching more jobs. It lists only missing batch and context combinations for the synthetic models at interval 1. A fresh run on another host has different binary hashes. Aggregate that host separately. To include the cost model in the report, pass `--maps PATH_TO_STA40 --sram PATH_TO_SRAM_JSON`. The 36 energy scenarios apply only to the two production builds. The step time assumes 40 ns per cycle. For prefill it measures the time to produce prompt logits, excluding host costs. For decode it measures one step across the batch. Aggregate throughput divides the number of tokens by step time.

Only a completed `results.json` can enter the report. Every row must match its own software memory image. Compare the same input data, input cache, output cache and logits across modes. Temporary GPT-2 buffers may differ between programs. The GPT-2 pilot validates its own transformed software image and checks unchanged data outside scratch space.

For older matched controls, run `ablation.py --pilot-results PILOT --vector-results VECTOR --out NEW_JSON` with the original [attention experiment](../attention/) reports. Use `--completed-pairs-only` only to extract fully verified pairs from an interrupted campaign. The report keeps those controls separate from the longer histories.
