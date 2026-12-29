# Query–key scheduling experiment

The integrated vector unit and the isolated active-row experiment have separate runners.

## Integrated vector execution

The compiler uses the original array schedule by default. For a core with
`GEMV_ENABLE=1` (the RTL default), pass `compiler_options=CompilerOptions(qkt_vector=True)`
to the decoder bundle builder. The option is also available as an explicit
`--candidate vector=qkt_vector` in `software/tools/optimization_matrix.py`.
The default combined candidate keeps the original instruction set.

The [selector](../../software/taccel/compiler/qkt_selection.py) considers one
decode query per stream. It checks INT8 cache geometry, scratch space and the
cost of a full-row array operation against serial vector operations. The
estimate includes setup, data feed, flush and writeback. For grouped heads
it also counts the packed query clear and transpose writes. It omits common
reads, instruction issue, burst splitting and quantization. The per-head
estimate ignores the savings from removing the transpose copy. The compiler
keeps the array on a tie or an unsupported input. The original schedule
must still fit the buffers. Review `qkt_selection` events in the decode
compiler's `compilation_metrics()["optimization_events"]`.

For a single stream, the compiler redirects an adjacent single-use key load
to WBUF. For grouped heads, it reuses one key matrix and one query scratch.
Each head writes its original ACCUM row. Both paths keep the original
dequantization, masking, attention–value product and downstream operations.
The instruction supports widths 16, 32 and 64 and up to 960 padded keys.
Read the [instruction contract](../../software/docs/isa_spec.md#vector-matmul)
for the encoding and bounds. An incompatible core faults on a vector
instruction. Compile with the option disabled for that core.

### Small integrated checks

Use a fresh build directory and the project Python environment. Run from
the repository root. These commands use the standard RTL with assertions,
the synthesizable helper and special-function units, and 16 MiB of simulated
memory. They do not need GPT-2 weights. Never reuse this runner for GPT-2.

```sh
set -eu
work=$(mktemp -d)
export PYTHONPATH=software PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
make -j1 -C rtl/verilator BUILD_DIR="$work/build" DRAM_SIZE_124M=16777216 test_decode run_program_synth
export TACCEL_VECTOR_RUNNER="$work/build/run_program_synth/Vtaccel_top"
python -m pytest -q software/tests/test_vector_*.py --verification-profile required
python experiments/attention/vector.py "$TACCEL_VECTOR_RUNNER" "$work/b1" --batch 1 --start 16
python experiments/attention/vector.py "$TACCEL_VECTOR_RUNNER" "$work/b16" --batch 16 --keep
python experiments/attention/vector.py "$TACCEL_VECTOR_RUNNER" "$work/b32" --batch 32 --start 1
```

The two-layer test uses four 16-element heads, nonzero synthetic weights
and a 64-key window. The software array reference builds the cache history.
Each schedule runs two consecutive hardware steps. Step two uses the
complete cache from its own first hardware step. Each step checks all logical
logits, the entire cache, immutable weights, vector dispatches and vector
busy cycles. A negative control clears the history and checks that the
logits change. The test also compares prefill instruction bytes.

Each `comparison.json` contains the program hashes and counters.
`vector_busy_cycles` is included in `busy_cycles.systolic`. Do not add them.
`--keep` preserves the final vector program, command, output, reference
logits and cache under `replay/`. Keep the matching runner for replay.

## Isolated active-row execution

Compare separate and packed heads with full and active rows. This experiment builds its own simulator from a disposable source copy. Its private row encoding stays in that copy.

## Running the experiment

Start at the repository root with the project Python environment, a C++17 compiler, Verilator, Make and patch. Use an empty output path outside the checkout. Run one command at a time. The example uses a temporary directory.

```sh
set -eu
work=$(mktemp -d)/attention
run=experiments/attention/run.py
python "$run" prepare "$work"
python "$run" controller "$work"
python "$run" software "$work"
python "$run" build "$work"
python "$run" pairs "$work"
python "$run" check "$work"
```

- `prepare` creates a new directory and applies [pilot.patch](pilot.patch) there. Use a clean checkout for the compiler and RTL sources. Start over in a new directory after changing the sources.
- `controller` builds the isolated array and checks 48 cases. It tests three seeds, four key widths, two mappings and two row policies. It verifies every live score and address, checks skipped writes and changes the row count after dispatch.
- `software` checks the stock image hashes and the compiler graphs. It generates 41 complete tiny decoder steps and two shorter-clear steps. It uses the software reference to prepare the cache history.
- `build` creates a 16 MiB Verilator runner with the chained array, synthesizable special functions, helper logic, fetch buffering and assertions. Use this runner only for the tiny experiment.
- `pairs` runs six two-step continuations. Run `python "$run" all "$work"` to include startup, prefetch and batch-one controls. Both commands resume at complete block boundaries. A repeated shorter-clear pair replaces its previous record.
- `check` verifies the stored controller and decoder records. It reports how many steps ran. Open `results/tiny.json` to check whether the entire 41-step matrix passed. The extra pair has its own `results/trim-hardware.json` file.
- Optional `python "$run" inputs "$work"` checks a separate explicit-token adapter with the repository's WikiText evaluation data and local tokenizer. It requires the Python tokenizers package. It uses a reduced vocabulary in the adapter tests. This command does not load GPT-2 weights.

## Scope

The private simulator encoding uses the MATMUL scalar-register bits for a row limit. Zero selects all 16 rows. The compiler marks only overwrite operations that compute the query–key product. The controller samples this value at dispatch. It shortens the first activation load, the final flush and the result writes. Unwritten rows retain old data. The existing special-function row field is unchanged. Do not mix experimental instructions and normal binaries.

Both main mappings use transposed key loads and disable value prefetch. The single-head case also tests omitting a redundant clear. The packed case tests clearing only the active query rows. It preserves the zeros between head blocks.

The small decoder has two layers, width 64, four heads, a 33-token vocabulary and a 64-key window. It uses deterministic nonzero synthetic weights and default scales. The batched initializer stores one logical logit row. Each batched decode stores 16. Every pair begins at position 62 from the same software history through position 61. Position 63 consumes the previous hardware output cache. The runner compares the complete cache and stored logits with the reference. This measures scheduling on a synthetic workload. It provides no language-quality or physical timing result.
