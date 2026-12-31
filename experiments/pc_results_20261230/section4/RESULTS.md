# Section 4. Trained GPT-2 124M: attention schedules at batch 1 and batch 16

**Status: complete.** All 108 hardware steps ran and were accepted: 12 schedules (2 at batch 1, 10 at batch 16) at 9 positions
each, in 48 block runs, with no fault, timeout or nonfinite value. No case remains.

Kind of result: **simulated**. Cycle counts and activity counters come from RTL simulation of the unmodified
design (and of the repository's own pilot patch) at revision `71e8bf0`. Tokens per second are **estimates** that
multiply those cycle counts by an assumed clock period; no clock was measured. Tables follow the text.

## Summary

1. **Strongest array baseline at batch 16: the stock compiled program** (`array`: heads packed in groups of 8 and
   4, full rows, value prefetch on). Nine steps of 16 tokens take 425,644,825 cycles, which is 11.28 tokens/s at
   an assumed 30 ns clock and 8.46 at 40 ns.
2. **None of the four primary pilot schedules beats it.** The fastest, `packed_live`, needs 453,285,913 cycles
   (6.5 % more). The pilot switches off value prefetch for every head map other than the stock one, and prefetch
   alone is worth 1.0805× (`stock_full` against `packed_full`, same head map and rows).
3. **Among the four primary schedules (36 steps, all accepted):** packing heads saves 1.137× with full rows and
   1.021× with active rows; active rows save 1.129× with separate heads and 1.015× with packed heads. The two
   gains overlap, because both remove array rows that hold no query: together they give 1.153×
   (`separate_full` to `packed_live`).
4. **Vector scores are the only win over the baseline:** 1.119× over nine steps at batch 16 (1.136× on the eight
   decode steps; the prefill step is the same array program) and 1.077× at batch 1 (1.086× on decode steps).
5. **Optimized clears save little.** Skipping the clear of a single-head query buffer saves 179,688 cycles per
   step (1.003×); shortening clears to the live rows saves 86,400 cycles per step (1.002×). `packed_trim`, the
   fastest schedule without value prefetch, still needs 452,508,313 cycles, 6.3 % more than the baseline.
6. **All schedules agree with each other.** At every position, every schedule gave bit-identical hardware
   logits and a bit-identical complete key/value cache from identical inputs (nine positions with ten schedules each at batch 16, nine positions with two schedules each at batch 1).
7. **The hardware does not always agree with the plain software model.** In 4 of the 18 batch-and-position
   cases (batch 1 position 254; batch 16 positions 0, 63 and 255) the logits and some cache bytes differ from
   the plain software run of the same program. In all of them, and in every other step, the software model with
   the hardware's GELU outputs substituted reproduces the hardware's whole data image bit for bit, with every
   substituted value within the documented band of 3 FP16 units. These are discrepancies against the plain
   software model, reported as such below; they are not passes against it.

## What was run

### Model and inputs

- **Weights:** the verified GPT-2 124M checkpoint (SHA-256 `e30b0d78…5fb8`, the tracked pin), rotated and
  calibrated exactly as the section 2 quality gate does (`weight_only_int8_quarot`, 8 calibration windows of 32
  tokens, percentile 99.9). The scale map's digest equals the gate's retained `scales.json`
  (`6cbefff5…8f4a`), and a batch-1 compile at the gate's 256-key window reproduces the gate's three program
  digests (`records/model/check_setup.json`).
- **Tokens:** the first 8,192 token IDs split into 16 lists of 512 (`streams.json`), digest
  `2ef4a877d868a30507da0288dd26d95f731c026a1f1b141d8f414f25c6a2411c` as required. Batch 1 uses stream zero.
  No calibration window equals a window of the 16 streams or of the gate's evaluation text (checked for exact
  whole windows only).
- **Window:** 512 keys, compiled at the actual batch size. Weights, resolved scales, precision and memory
  settings are the same for every schedule of a batch size (digests in `records/plan/`).
- **Simulator builds**, all with 1 GiB of DRAM, the fetch buffer and both synthesizable datapaths, run with
  `--fast-beats --beat-interval 1`:

  | Role | Source | Vector unit | Binary SHA-256 | Used by |
  |---|---|---|---|---|
  | off | unpatched tree | `GEMV_ENABLE=1'b0` | `d31e55648edfa273987b44bb936331e9001a2705c5794250b728c483d0fc453b` | `array` |
  | on | unpatched tree | `GEMV_ENABLE=1'b1` | `82541a9cbc53e93059b7711c35d01aeef01b0561584b42eb13fbcff0a57711a8` | `vector` |
  | pilot | tree with `experiments/attention/pilot.patch` | `GEMV_ENABLE=1'b1` | `34ab8603db377f0213294a0b17930a0d1c4b4caff9f7b3a7cf548ee9f4644b95` | all other schedules |

  The "on" binary is byte-identical to the default 1 GiB build used in sections 1 and 2. The patch was applied
  exactly (`pilot/applied.diff`), and the patched copy's golden simulator, instruction set, assembler and
  runtime are identical to the unpatched tree's (`pilot/frozen_identity.json`).

### Schedules

| Schedule | Batch | Head products | Rows computed | Value prefetch | Scores on | Other |
|---|---|---|---|---|---|---|
| `array` | 1, 16 | stock (groups of 8 and 4) | full | on | array | the stock program |
| `vector` | 1, 16 | stock | full | on | vector unit in decode, array in prefill | stock compiler with `qkt_vector` |
| `stock_full` | 16 | stock | full | on | array | the same program as `array`, on the pilot runner |
| `separate_full` | 16 | one per head | full | off | array | primary |
| `separate_live` | 16 | one per head | active only | off | array | primary |
| `packed_full` | 16 | groups of 8 and 4 | full | off | array | primary |
| `packed_live` | 16 | groups of 8 and 4 | active only | off | array | primary |
| `separate_skip_zero_full` | 16 | one per head | full | off | array | clear of a single-head query buffer skipped |
| `separate_skip_zero_live` | 16 | one per head | active only | off | array | as above |
| `packed_trim` | 16 | groups of 8 and 4 | active only | off | array | clears shortened to the live rows (`experiments/attention/trim.py`) |

All ten batch-16 programs hold 2,304 transposed key loads per step, except the decode program of `vector`, whose
2,304 score products all go to the vector unit and need none. At batch 16 the stock program and `packed_full`
compute the same products (identical array busy cycles); they differ in value prefetch.

### Positions and histories

- Four blocks of consecutive positions: 0–2, 62–63, 254–255 and 510–511.
- Block 0 starts from an empty cache. The other blocks start from a **software** cache checkpoint holding 62,
  254 or 510 preceding tokens, generated on the golden simulator with the stock program at the same batch size
  (`records/ref_b1`, `records/ref_b16`). Every schedule starts a block from the same checkpoint.
- Inside a block, each later step consumes that schedule's own previous **hardware** cache.
- These are continuations from software checkpoints. They are not continuous hardware generation: the hardware
  did not produce the 62-, 254- or 510-token histories.

### Checks on every step

1. Compile: program digests, counts of products, marked rows and transposed loads against the model shape; an
   active-row program must equal its full-row program once the row marks are masked; `packed_trim` may differ
   from `packed_live` only in the length of its clears.
2. Software run of exactly the step's program and input on the golden simulator. When the input cache lies on
   the stock software history, this schedule's software logits and cache must equal that history's.
3. Active-row schedules: a second software run with junk in the buffers and a marker written over every row the
   pilot hardware leaves unwritten must give the same logits and cache. This shows that nothing reads a skipped
   row.
4. Hardware run; no fault, timeout or nonfinite value.
5. Hardware logits and complete cache against the software run of step 2. If the hardware's data image is not
   byte-identical, the differing tensors are named and the software model is run once more with the hardware's
   GELU outputs substituted. The step is accepted only if every substituted value is within 3 FP16 units of the
   model's own and this run reproduces the hardware image bit for bit.
6. Across schedules, per position: identical input caches, identical software outputs, identical hardware logits
   and caches.

The driver is `driver/s4.py`, version 3 (SHA-256 `09d3f7bcb743109fb6f5cff23ad2e68af12a85dfef99a24a88b8c2631b3f2ae6`,
recorded in every step). It is local; nothing in the repository was changed. Before the GPT-2 runs it was tested
on the two-layer synthetic model against the attention experiment's own records (40 hardware steps equal in
program, input cache, logits, cache, cycles and counters, plus a negative control that must fail), and its GELU
substitution was tested in software on three batch-16 schedules (`records/preflight/`: an unchanged image is
reproduced; an image with one GELU word, one logit bit and one cache byte altered is rejected).

## Results

### Correctness

- All 108 steps passed checks 1 to 5.
- In 76 steps the hardware's logits and complete cache equal the plain software run. In the other 32 (the four
  cases of summary point 7 on every schedule: 2 steps at batch 1, 30 at batch 16) they differ, and the step was
  accepted through the run with the hardware's GELU outputs substituted. No step's whole data image equals the
  plain software run's, because every step has GELU words that differ inside the band.
- In all 36 active-row steps the software run with junk-filled buffers and marked rows gave the same data image
  as the plain software run, and the hardware reported a row limit for exactly the products the program marks.
- In the 86 steps whose input cache lies on the stock software history, the schedule's software logits and
  cache equal that history's. The other 22 steps follow a step whose hardware cache differed (see below).
- The software histories are complete through position 511 at both batch sizes
  (`summary/reference_history_status.json`).
- Across schedules: in all 18 batch-and-position cases the schedules have identical input caches, identical
  software outputs and bit-identical hardware logits and caches (`summary/cross_schedule_checks.json`). The four
  logits-capture reruns reproduced their main runs in digests and cycle counts.
- `stock_full` equals `array` in cycles and in every counter at all nine positions, so the pilot runner does not
  change the timing of a program that carries no row marks.

### Performance, batch 1

`vector` needs 146,066,972 cycles for the nine steps against 157,264,508 for `array`: 1.077×, or 1.086× on the
eight decode steps. At an assumed 30 ns clock that is 2.05 against 1.91 tokens/s. The memory interface moves 9.6
bytes per cycle of its 16-byte ceiling in `array`. No other head map and no active-row schedule was run at batch
1 (see limits).

### Performance, batch 16

The summary above gives the main ratios; the tables give every step. Three further points:

- **Where the time goes.** In `array`, the array is busy for 47 % of the cycles and the program waits on the
  memory interface for 28 % (`SYNC wait cycles, dma`). Switching prefetch off moves no fewer bytes (DMA read and
  write bytes are identical in `packed_full` and `array`) but raises that wait from 119,935,833 to 154,619,817
  cycles.
- **Memory service.** The interface moves 6.6 bytes per cycle of its 16-byte ceiling in `array` (41.5 %) and 7.4
  in `vector` (46.2 %), with one 16-byte beat allowed every cycle.
- **Growth with history.** A decode step costs 2,345,493 cycles more at position 510 than at position 1 in every
  batch-16 schedule, which is 4 to 6 % of a step.

### Secondary tests

Each is compared with the schedule that differs from it in that one respect (table "One change at a time") and
with the fastest array schedule (table "Every complete schedule…").

- **Value prefetch:** on in the stock program only. 1.0805× against `packed_full`.
- **Vector scores:** 1.119× against `array`; 45,416,448 vector busy cycles replace 51,216,384 array busy cycles
  and remove 39,453,984 cycles of waiting on the memory interface.
- **Optimized clears:** skipping single-head clears gives 1.0031× against `separate_full` and 1.0035× against
  `separate_live` (179,688 cycles per step; 21,233,664 fewer bytes read over the nine steps). Clears shortened to
  the live rows give 1.0017× against `packed_live` (86,400 cycles per step; 12,386,304 fewer bytes read). All
  three schedules stay slower than the fastest array schedule: 0.817, 0.923 and 0.941 of its speed.

## Numerical discrepancies against the plain software model

The hardware GELU may differ from the software model's by up to 3 FP16 units
(`software/tools/rtl_cosim.py`, `_OPCODE_ULP_BAND = {0x1B: 3}`); every other operation is exact. In every step
some GELU output words differ inside that band (42 to 440 of 36,864 words at batch 1; 837 to 6,802 of 589,824 at
batch 16). In most steps the difference stops there: logits and cache equal the plain software run.

In four cases it does not stop. The first tensor that then differs by more than the band is the `fc2` output
computed from a GELU output (block 3 at batch 1 position 254; blocks 2, 1 and 7 at batch 16 positions 0, 63 and
255), and from there the difference spreads to later layers, the logits and the cache entries written by the
step. Sizes are in the tables "Steps whose logits or cache differ…".

- **Which reference matched the hardware:** the plain software model did not. The software model with the
  hardware's own GELU outputs substituted, and nothing else changed, matched bit for bit, in these steps and in
  all others.
- **Same result on every schedule and runner build:** the hardware logits and caches of these steps are
  bit-identical across all schedules, so the differences do not depend on the schedule or on the vector unit.
- **Effect on the predicted tokens** (table "Effect of the differences…"): 34 stored logit rows differ (1 at batch 1
  position 254; 1, 16 and 16 at batch 16 positions 0, 63 and 255).
  - The most likely token changes in 2 of them. In both, the software model's two best tokens were almost or
    exactly level: 0.0078 apart (batch 16 position 0, stream 15: token 198 becomes 11) and tied (position 63,
    stream 3: token 389 becomes 407).
  - The largest logit differences (up to 5.0, at position 63 stream 4) are mostly a common shift of the whole
    row (mean shift 4.33 there), which the softmax removes. After the softmax, the largest change in any
    token's log-probability is 0.75, a factor of 2.1 in that token's probability.
  - The negative log-likelihood of the correct next token changes by at most 0.182 in a row (position 63);
    0.128 at position 255, 0.031 at batch 1 position 254 and 0.0025 at position 0.
- **What follows inside a block:** when a step's cache differs, the next step of that block starts from a cache
  that is no longer on the software history (batch 1 position 255; batch 16 positions 1 and 2). Those steps are
  still checked against the software run of the same program on the same input, and across schedules.
- This is not a statement about model quality. Section 2 measures quality at batch 1 in software; no quality
  figure was measured for batch 16 (see limits).

## Limits and unsupported configurations

- **Value prefetch with any pilot head map.** `pilot.patch` sets `kv_prefetched` only when `PILOT_MAP` is
  `stock`. Prefetch combined with separate heads, with packed heads under the pilot map, or with active rows
  cannot be compiled without changing the patch, so "fastest primary schedule plus prefetch" was not run.
- **Vector scores with active rows (the combined case).** No separate schedule exists at batch 16. When the
  compiler selects vector scores it emits the vector products and returns before the array score product that
  carries the row mark (`w8a16_emit/packed_attn.py`), and the row marks act on score products only: 2,304 head
  scores per step (in 2,304 separate or 384 packed products), the same scores that `vector` sends to the vector
  unit as 2,304 products. `experiments/evaluation/README.md` says
  the same of the small model. Vector-only (`vector`) and active-only (`separate_live`, `packed_live`,
  `separate_skip_zero_live`, `packed_trim`) results are kept apart, and no combined figure is given.
- **Skipped single-head clears with packed heads.** The switch acts only when a product holds one head.
- **Active rows and head maps at batch 1.** Not run; the task asks for these comparisons at batch 16. The
  patch's head-map and row switches act only in the compiler's multi-stream branch. The experiment's marker for
  single-stream programs (`experiments/evaluation/gpt_active.py`) accepts only the generated two-layer,
  four-head decoder. Missing capability: a row marker for the 124M single-stream program, with every marked
  product, skipped write and reader verified.
- **Attention scales at batch 16.** The batch-16 compile asks for 11,664 per-stream attention scale names that the
  calibration does not provide and uses defaults (6/127, and 1.0 for the attention output), and it never looks up
  432 calibrated per-head load and softmax scales (`records/plan/scales_b16_array.json`). Batch 1 misses only 144
  score scales. Batch 1 and batch 16 are therefore not the same numerics, and no batch-16 quality claim is made.
- **Batched prefill stores one logits row** (the last stream's), so position 0 at batch 16 compares one row.
- **The pilot runner contains the vector unit, idle.** Its results say nothing about the area, timing or energy
  of a design built with active rows only. No area, timing or energy figure is given anywhere in this section.
- **Nine positions per schedule,** not a 512-token generation. Tokens per second are means over those positions
  at assumed 30 ns and 40 ns clocks (the block-level periods used in `experiments/cost`), not measured or routed
  clocks.
- **Nothing here says anything about trained Llama or Qwen2.** Only GPT-2 124M was run.

## Files

| Path | Content |
|---|---|
| `summary/steps.csv` | one row per hardware step: cycles, activity, transfer bytes, memory service, waits, cache bytes, digests, comparison results |
| `summary/totals_by_schedule.json`, `summary/cross_schedule_checks.json`, `summary/reference_history_status.json` | sums, the per-position agreement checks, state of the software histories |
| `summary/tables.md` | the tables below, as generated by `scripts/04n_report.py` |
| `records/steps/<schedule>/block_*.json` | raw step records with all runner counters |
| `records/attempts/` | every attempt, failed ones included: commands, raw runner counter JSON, difference records (`difference_p*.json.gz`, gzip of the driver's files; their original digests are in `records/difference_records_uncompressed.sha256`) |
| `records/plan/`, `records/model/`, `records/ref_b1/`, `records/ref_b16/`, `records/preflight/` | compile plans and scale lookups, model setup, software histories, software pre-checks |
| `records/steps_v2/` | batch-1 block 0 under driver version 2 (same cycles, digests and differences as version 3) |
| `logits_capture/` | reruns of single blocks that keep both logits sets, with `analysis.json`; step and attempt records of each rerun under `run/` |
| `selftest/` | the driver's small-model self-test records: `tiny`, `tiny_reloc` (version 1), `tiny_v2*` (version 2), `tiny_v3*` (version 3), each with its negative-control log |
| `pilot/` | the patch as applied, proof that the patched copy's reference files are unchanged, and the attention experiment's own records that the self-test compares with (`results/`) |
| `driver/` | `s4.py` (version 3), `s4_v1.py`, `s4_v2.py`, `logits_capture.py`, `tiny_compare.py` |

Failed attempts kept: the first batch-1 block-0 runs under driver version 1 (`records/attempts/b1_*_block0_20261231T00*`),
which required a byte-identical data image and stopped on the GELU band; nothing else failed in this section's
GPT-2 runs.

## Batch 1

### Cycles per step (batch 1)

| Schedule | What it is | p0 | p1 | p2 | p62 | p63 | p254 | p255 | p510 | p511 | Sum | `array` sum ÷ this sum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `array` | stock program; runner without the vector unit | 15,076,513 | 17,714,099 | 17,714,387 | 17,731,667 | 17,731,956 | 17,786,964 | 17,787,251 | 17,860,692 | 17,860,979 | 157,264,508 (9 steps) | 1.0000 |
| `vector` | stock program with vector scores; runner with the vector unit | 15,076,513 | 16,314,407 | 16,314,695 | 16,331,975 | 16,332,264 | 16,387,272 | 16,387,559 | 16,461,000 | 16,461,287 | 146,066,972 (9 steps) | 1.0767 |

### One change at a time (batch 1)

Sums run over the positions both schedules completed. A ratio above 1 means the change saves cycles.

| Change | With | Without | Steps | Cycles with | Cycles without | Without ÷ with | Cycles saved per step | Without ÷ with, decode steps only |
|---|---|---|---|---|---|---|---|---|
| Vector scores instead of array scores, stock program | `vector` | `array` | 9 | 146,066,972 | 157,264,508 | 1.0767 | 1,244,171 | 1.0855 |

### Every complete schedule against the fastest array schedules (batch 1)

Fastest schedule that uses no vector unit: `array` (157,264,508 cycles over 9 steps).

| Schedule | Cycles | Fastest array schedule ÷ this | Fastest primary ÷ this | Tokens/s at 30 ns (assumed) | Tokens/s at 40 ns (assumed) | Mean step time at 30 ns, s | Mean step time at 40 ns, s |
|---|---|---|---|---|---|---|---|
| `array` | 157,264,508 | 1.0000 | — | 1.908 | 1.431 | 0.524 | 0.699 |
| `vector` | 146,066,972 | 1.0767 | — | 2.054 | 1.540 | 0.487 | 0.649 |

### Activity, summed over each schedule's steps (batch 1)

| Schedule | Steps | Cycles | Array busy cycles | Vector busy cycles | Vector dispatches | SFU busy cycles | Instructions retired | DMA read bytes | DMA write bytes | Bytes moved per cycle | Share of the 16-byte ceiling | Instruction-fetch stall cycles | SYNC wait cycles, dma | SYNC wait cycles, sfu | SYNC wait cycles, systolic | Cache bytes changed | Products with a row mark | Simulation wall time, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `array` | 9 | 157,264,508 | 98,548,614 | 0 | 0 | 4,961,799 | 836,286 | 1,452,170,304 | 52,413,120 | 9.567 | 59.8 % | 5,210,415 | 32,947,727 | 4,854,897 | 97,852,671 | 161,482 | 0 | 2,860 |
| `vector` | 9 | 146,066,972 | 91,876,230 | 2,838,528 | 1,152 | 4,961,799 | 831,870 | 1,452,170,304 | 52,413,120 | 10.301 | 64.4 % | 5,210,415 | 32,947,727 | 4,854,897 | 94,018,815 | 161,482 | 0 | 1,562 |

### Agreement across schedules and with the software model (batch 1)

| Position | Schedules | Hardware logits and cache identical across schedules | Same input cache | Software runs identical across schedules | Input cache is | Hardware logits and cache equal the plain software run | GELU words differing | Largest GELU difference, FP16 units | Logit words differing | Rows with another top-1 token | Cache bytes differing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | yes | yes | yes | software history | 2 of 2 | 440 | 3 | 0 | 0 | 0 |
| 1 | 2 | yes | yes | yes | software history | 2 of 2 | 42 | 2 | 0 | 0 | 0 |
| 2 | 2 | yes | yes | yes | software history | 2 of 2 | 123 | 2 | 0 | 0 | 0 |
| 62 | 2 | yes | yes | yes | software history | 2 of 2 | 111 | 3 | 0 | 0 | 0 |
| 63 | 2 | yes | yes | yes | software history | 2 of 2 | 120 | 3 | 0 | 0 | 0 |
| 254 | 2 | yes | yes | yes | software history | 0 of 2 | 134 | 3 | 50,257 | 0 | 5,788 |
| 255 | 2 | yes | yes | yes | previous hardware output | 2 of 2 | 146 | 2 | 0 | 0 | 0 |
| 510 | 2 | yes | yes | yes | software history | 2 of 2 | 166 | 3 | 0 | 0 | 0 |
| 511 | 2 | yes | yes | yes | software history | 2 of 2 | 111 | 3 | 0 | 0 | 0 |

### Steps whose logits or cache differ from the plain software run (batch 1)

Taken from the difference records of the `array` schedule. In every one of these steps the software model with the hardware's GELU outputs substituted reproduced the hardware's whole data image. The fifth column passes over tensors that differ by no more than the GELU band of 3 FP16 units: at batch 1 those are unused buffer rows that still hold copies of GELU outputs.

| Position | Companion run reproduces the hardware image | GELU words differing | By size of the GELU difference | First tensor other than a GELU output that differs by more than the band, in allocation order | Logit rows differing | Logit words differing | Largest logit difference | Largest logit difference, FP16 units | Rows with another top-1 token | Cache bytes differing | Largest cache difference, INT8 steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 254 | yes | 134 of 36,864 | 1 unit: 114, 2 units: 17, 3 units: 3 | `block3_fc2_w8a16_out_fp32`: 667 words, largest 0.00195312 | 1 of 1 | 50,257 of 50,257 | 1.375 | 22 | 0 | 5,788 of 18,874,368 | 4 |

## Batch 16

### Cycles per step (batch 16)

| Schedule | What it is | p0 | p1 | p2 | p62 | p63 | p254 | p255 | p510 | p511 | Sum | `array` sum ÷ this sum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `array` | stock program; runner without the vector unit | 46,191,466 | 46,481,263 | 46,485,874 | 46,762,368 | 46,766,959 | 47,647,101 | 47,651,696 | 48,826,756 | 48,831,342 | 425,644,825 (9 steps) | 1.0000 |
| `stock_full` | stock program; pilot runner | 46,191,466 | 46,481,263 | 46,485,874 | 46,762,368 | 46,766,959 | 47,647,101 | 47,651,696 | 48,826,756 | 48,831,342 | 425,644,825 (9 steps) | 1.0000 |
| `vector` | stock program with vector scores; runner with the vector unit | 46,191,466 | 40,822,471 | 40,827,082 | 41,103,576 | 41,108,167 | 41,988,309 | 41,992,904 | 43,167,964 | 43,172,550 | 380,374,489 (9 steps) | 1.1190 |
| `separate_full` | primary: one product per head, full rows | 56,978,986 | 57,268,783 | 57,273,394 | 57,549,888 | 57,554,479 | 58,434,621 | 58,439,216 | 59,614,276 | 59,618,862 | 522,732,505 (9 steps) | 0.8143 |
| `separate_live` | primary: one product per head, active rows | 50,343,466 | 50,633,263 | 50,637,874 | 50,914,368 | 50,918,959 | 51,799,101 | 51,803,696 | 52,978,756 | 52,983,342 | 463,012,825 (9 steps) | 0.9193 |
| `packed_full` | primary: packed heads, full rows | 49,999,978 | 50,289,775 | 50,294,386 | 50,570,880 | 50,575,471 | 51,455,613 | 51,460,208 | 52,635,268 | 52,639,854 | 459,921,433 (9 steps) | 0.9255 |
| `packed_live` | primary: packed heads, active rows | 49,262,698 | 49,552,495 | 49,557,106 | 49,833,600 | 49,838,191 | 50,718,333 | 50,722,928 | 51,897,988 | 51,902,574 | 453,285,913 (9 steps) | 0.9390 |
| `separate_skip_zero_full` | separate heads, full rows, single-head clears skipped | 56,799,298 | 57,089,095 | 57,093,706 | 57,370,200 | 57,374,791 | 58,254,933 | 58,259,528 | 59,434,588 | 59,439,174 | 521,115,313 (9 steps) | 0.8168 |
| `separate_skip_zero_live` | separate heads, active rows, single-head clears skipped | 50,163,778 | 50,453,575 | 50,458,186 | 50,734,680 | 50,739,271 | 51,619,413 | 51,624,008 | 52,799,068 | 52,803,654 | 461,395,633 (9 steps) | 0.9225 |
| `packed_trim` | packed heads, active rows, clears shortened to the live rows | 49,176,298 | 49,466,095 | 49,470,706 | 49,747,200 | 49,751,791 | 50,631,933 | 50,636,528 | 51,811,588 | 51,816,174 | 452,508,313 (9 steps) | 0.9406 |

### The four primary schedules, 36 steps (batch 16)

| Head products | Full rows, cycles | Active rows, cycles | Full ÷ active |
|---|---|---|---|
| separate | 522,732,505 | 463,012,825 | 1.1290 |
| packed | 459,921,433 | 453,285,913 | 1.0146 |
| separate ÷ packed | 1.1366 | 1.0215 |  |

### One change at a time (batch 16)

Sums run over the positions both schedules completed. A ratio above 1 means the change saves cycles.

| Change | With | Without | Steps | Cycles with | Cycles without | Without ÷ with | Cycles saved per step | Without ÷ with, decode steps only |
|---|---|---|---|---|---|---|---|---|
| Packed heads instead of separate, full rows | `packed_full` | `separate_full` | 9 | 459,921,433 | 522,732,505 | 1.1366 | 6,979,008 | 1.1362 |
| Packed heads instead of separate, active rows | `packed_live` | `separate_live` | 9 | 453,285,913 | 463,012,825 | 1.0215 | 1,080,768 | 1.0214 |
| Active rows instead of full, separate heads | `separate_live` | `separate_full` | 9 | 463,012,825 | 522,732,505 | 1.1290 | 6,635,520 | 1.1286 |
| Active rows instead of full, packed heads | `packed_live` | `packed_full` | 9 | 453,285,913 | 459,921,433 | 1.0146 | 737,280 | 1.0146 |
| Value prefetch on (stock program) instead of off, packed heads, full rows | `stock_full` | `packed_full` | 9 | 425,644,825 | 459,921,433 | 1.0805 | 3,808,512 | 1.0803 |
| Single-head clears skipped, separate heads, full rows | `separate_skip_zero_full` | `separate_full` | 9 | 521,115,313 | 522,732,505 | 1.0031 | 179,688 | 1.0031 |
| Single-head clears skipped, separate heads, active rows | `separate_skip_zero_live` | `separate_live` | 9 | 461,395,633 | 463,012,825 | 1.0035 | 179,688 | 1.0035 |
| Clears shortened to the live rows, packed heads, active rows | `packed_trim` | `packed_live` | 9 | 452,508,313 | 453,285,913 | 1.0017 | 86,400 | 1.0017 |
| Vector scores instead of array scores, stock program | `vector` | `array` | 9 | 380,374,489 | 425,644,825 | 1.1190 | 5,030,037 | 1.1355 |
| Pilot runner instead of the stock runner, same stock program | `stock_full` | `array` | 9 | 425,644,825 | 425,644,825 | 1.0000 | 0 | 1.0000 |

### Every complete schedule against the fastest array schedules (batch 16)

Fastest schedule that uses no vector unit: `array`, `stock_full` (425,644,825 cycles over 9 steps). Fastest of the four primary schedules: `packed_live` (453,285,913 cycles).

| Schedule | Cycles | Fastest array schedule ÷ this | Fastest primary ÷ this | Tokens/s at 30 ns (assumed) | Tokens/s at 40 ns (assumed) | Mean step time at 30 ns, s | Mean step time at 40 ns, s |
|---|---|---|---|---|---|---|---|
| `array` | 425,644,825 | 1.0000 | 1.0649 | 11.277 | 8.458 | 1.419 | 1.892 |
| `stock_full` | 425,644,825 | 1.0000 | 1.0649 | 11.277 | 8.458 | 1.419 | 1.892 |
| `vector` | 380,374,489 | 1.1190 | 1.1917 | 12.619 | 9.464 | 1.268 | 1.691 |
| `separate_full` | 522,732,505 | 0.8143 | 0.8671 | 9.183 | 6.887 | 1.742 | 2.323 |
| `separate_live` | 463,012,825 | 0.9193 | 0.9790 | 10.367 | 7.775 | 1.543 | 2.058 |
| `packed_full` | 459,921,433 | 0.9255 | 0.9856 | 10.437 | 7.827 | 1.533 | 2.044 |
| `packed_live` | 453,285,913 | 0.9390 | 1.0000 | 10.589 | 7.942 | 1.511 | 2.015 |
| `separate_skip_zero_full` | 521,115,313 | 0.8168 | 0.8698 | 9.211 | 6.908 | 1.737 | 2.316 |
| `separate_skip_zero_live` | 461,395,633 | 0.9225 | 0.9824 | 10.403 | 7.802 | 1.538 | 2.051 |
| `packed_trim` | 452,508,313 | 0.9406 | 1.0017 | 10.608 | 7.956 | 1.508 | 2.011 |

### Activity, summed over each schedule's steps (batch 16)

| Schedule | Steps | Cycles | Array busy cycles | Vector busy cycles | Vector dispatches | SFU busy cycles | Instructions retired | DMA read bytes | DMA write bytes | Bytes moved per cycle | Share of the 16-byte ceiling | Instruction-fetch stall cycles | SYNC wait cycles, dma | SYNC wait cycles, sfu | SYNC wait cycles, systolic | Cache bytes changed | Products with a row mark | Simulation wall time, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `array` | 9 | 425,644,825 | 200,860,470 | 0 | 0 | 79,498,170 | 1,875,370 | 2,719,003,200 | 109,728,960 | 6.646 | 41.5 % | 10,164,259 | 119,935,833 | 79,129,260 | 198,354,447 | 2,545,287 | 0 | 3,743 |
| `stock_full` | 9 | 425,644,825 | 200,860,470 | 0 | 0 | 79,498,170 | 1,875,370 | 2,719,003,200 | 109,728,960 | 6.646 | 41.5 % | 10,164,259 | 119,935,833 | 79,129,260 | 198,354,447 | 2,545,287 | 0 | 3,824 |
| `vector` | 9 | 380,374,489 | 149,644,086 | 45,416,448 | 18,432 | 79,498,170 | 1,909,162 | 2,700,128,832 | 109,728,960 | 7.387 | 46.2 % | 10,504,387 | 80,481,849 | 79,101,804 | 192,116,751 | 2,545,287 | 0 | 3,477 |
| `separate_full` | 9 | 522,732,505 | 263,344,950 | 0 | 0 | 79,498,170 | 2,013,610 | 2,719,003,200 | 109,728,960 | 5.411 | 33.8 % | 8,404,939 | 154,183,173 | 79,101,612 | 262,532,367 | 2,545,287 | 0 | 5,068 |
| `separate_live` | 9 | 463,012,825 | 203,625,270 | 0 | 0 | 79,498,170 | 2,013,610 | 2,719,003,200 | 109,728,960 | 6.109 | 38.2 % | 8,404,939 | 154,183,173 | 79,101,612 | 202,812,687 | 2,545,287 | 20,736 | 4,750 |
| `packed_full` | 9 | 459,921,433 | 200,860,470 | 0 | 0 | 79,498,170 | 1,892,650 | 2,719,003,200 | 109,728,960 | 6.150 | 38.4 % | 7,965,379 | 154,619,817 | 79,122,348 | 200,092,815 | 2,545,287 | 0 | 4,323 |
| `packed_live` | 9 | 453,285,913 | 194,224,950 | 0 | 0 | 79,498,170 | 1,892,650 | 2,719,003,200 | 109,728,960 | 6.241 | 39.0 % | 7,965,379 | 154,619,817 | 79,122,348 | 193,457,295 | 2,545,287 | 3,456 | 5,331 |
| `separate_skip_zero_full` | 9 | 521,115,313 | 263,344,950 | 0 | 0 | 79,498,170 | 1,930,666 | 2,697,769,536 | 109,728,960 | 5.387 | 33.7 % | 7,064,119 | 154,176,261 | 79,081,092 | 262,532,367 | 2,545,287 | 0 | 4,596 |
| `separate_skip_zero_live` | 9 | 461,395,633 | 203,625,270 | 0 | 0 | 79,498,170 | 1,930,666 | 2,697,769,536 | 109,728,960 | 6.085 | 38.0 % | 7,064,119 | 154,176,261 | 79,081,092 | 202,812,687 | 2,545,287 | 20,736 | 4,378 |
| `packed_trim` | 9 | 452,508,313 | 194,224,950 | 0 | 0 | 79,498,170 | 1,892,650 | 2,706,616,896 | 109,728,960 | 6.224 | 38.9 % | 7,637,059 | 154,172,265 | 79,122,348 | 193,457,295 | 2,545,287 | 3,456 | 4,369 |

### Agreement across schedules and with the software model (batch 16)

| Position | Schedules | Hardware logits and cache identical across schedules | Same input cache | Software runs identical across schedules | Input cache is | Hardware logits and cache equal the plain software run | GELU words differing | Largest GELU difference, FP16 units | Logit words differing | Rows with another top-1 token | Cache bytes differing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | yes | yes | yes | software history | 0 of 10 | 6,802 | 3 | 50,257 | 1 | 13,186 |
| 1 | 10 | yes | yes | yes | previous hardware output | 10 of 10 | 837 | 3 | 0 | 0 | 0 |
| 2 | 10 | yes | yes | yes | previous hardware output | 10 of 10 | 1,158 | 3 | 0 | 0 | 0 |
| 62 | 10 | yes | yes | yes | software history | 10 of 10 | 1,440 | 3 | 0 | 0 | 0 |
| 63 | 10 | yes | yes | yes | software history | 0 of 10 | 1,504 | 3 | 730,832 | 1 | 33,805 |
| 254 | 10 | yes | yes | yes | software history | 10 of 10 | 1,579 | 3 | 0 | 0 | 0 |
| 255 | 10 | yes | yes | yes | software history | 0 of 10 | 1,385 | 3 | 758,364 | 0 | 10,316 |
| 510 | 10 | yes | yes | yes | software history | 10 of 10 | 1,586 | 3 | 0 | 0 | 0 |
| 511 | 10 | yes | yes | yes | software history | 10 of 10 | 1,700 | 3 | 0 | 0 | 0 |

### Steps whose logits or cache differ from the plain software run (batch 16)

Taken from the difference records of the `array` schedule. In every one of these steps the software model with the hardware's GELU outputs substituted reproduced the hardware's whole data image. The fifth column passes over tensors that differ by no more than the GELU band of 3 FP16 units: at batch 1 those are unused buffer rows that still hold copies of GELU outputs.

| Position | Companion run reproduces the hardware image | GELU words differing | By size of the GELU difference | First tensor other than a GELU output that differs by more than the band, in allocation order | Logit rows differing | Logit words differing | Largest logit difference | Largest logit difference, FP16 units | Rows with another top-1 token | Cache bytes differing | Largest cache difference, INT8 steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | yes | 6,802 of 589,824 | 1 unit: 5,328, 2 units: 1,213, 3 units: 261 | `block2_fc2_w8a16_out_fp32`: 19 words, largest 0.25 | 1 of 1 | 50,257 of 50,257 | 0.71875 | 57 | 1 | 13,186 of 301,989,888 | 2 |
| 63 | yes | 1,504 of 589,824 | 1 unit: 1,319, 2 units: 158, 3 units: 27 | `block1_fc2_w8a16_out_fp32`: 651 words, largest 0.00537109 | 16 of 16 | 730,832 of 804,112 | 5 | 65 | 1 | 33,805 of 301,989,888 | 5 |
| 255 | yes | 1,385 of 589,824 | 1 unit: 1,191, 2 units: 174, 3 units: 20 | `block7_fc2_w8a16_out_fp32`: 683 words, largest 0.00756836 | 16 of 16 | 758,364 of 804,112 | 1.5 | 24 | 0 | 10,316 of 301,989,888 | 4 |

## Effect of the differences on the predicted tokens

From the logits captures (`section4/logits_capture/<name>/analysis.json`): reruns of single blocks that keep the software and the hardware logits of every stored row. Targets are the next token of each stream.

| Capture | Positions | Stored rows | Rows with differing logits | Rows with another top-1 token | Largest software top-1 margin among those rows | Largest logit difference | Largest log-probability difference | Mean target NLL, software | Mean target NLL, hardware | Largest per-row target NLL difference | Top-1 equals target, software / hardware |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `b16_packed_live_blk0` | 0, 1, 2 | 33 | 1 | 1 | 0.0078125 | 0.71875 | 0.3256 | 7.163188 | 7.163111 | 0.0025 | 1 / 1 |
| `b16_packed_live_blk1` | 62, 63 | 32 | 16 | 1 | 0 | 5 | 0.7499 | 3.656810 | 3.652018 | 0.1821 | 9 / 9 |
| `b16_packed_live_blk2` | 254, 255 | 32 | 16 | 0 | — | 1.5 | 0.5645 | 3.878190 | 3.879232 | 0.1283 | 9 / 9 |
| `b1_array_blk2` | 254, 255 | 2 | 1 | 0 | — | 1.375 | 0.4685 | 3.412353 | 3.427862 | 0.0310 | 0 / 0 |
| `selftest_tiny_b16_packed_live` | 0, 1, 2 | 33 | 0 | 0 | — | 0 | 0.0000 | — | — | — | — |

