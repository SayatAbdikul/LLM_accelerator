# Query–key scheduling experiment

Compare separate and packed heads with full and active rows. The experiment builds its own simulator from a disposable source copy. It leaves the normal compiler, instruction set and simulator build unchanged.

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
