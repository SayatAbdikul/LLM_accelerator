# Variable-length attention on trained GPT-2 124M: fixed and variable vector schedules

Run on the Linux PC on 2026-12-31 and 2027-01-01. Everything stayed local: nothing was committed, pushed or uploaded.
Chip cycles below are counters of the simulated design and do not depend on the host. Wall time and memory are
the simulator's on this shared PC and say nothing about the chip.

## Answers

- **The two schedules matched.** At all 9 positions (the prefill and 8 decode steps) the
  stored logits rows and the complete KV cache of the variable schedule are byte-for-byte those of the fixed
  schedule: 6,483,153 logits words and 2,717,908,992 cache bytes compared, no difference.
- **64 live keys (position 63):** 41,108,167 cycles fixed, 26,273,095 variable: 36.09 % fewer cycles,
  fixed-to-variable ratio 1.5646. Vector busy cycles 5,677,056 → 709,632; DMA read bytes
  299,919,744 → 165,734,784 (134,184,960 fewer).
- **Full-window controls (positions 510, 511): no regression.** The variable schedule ran the same program
  (same SHA-256) with every deterministic counter equal, cycles included. Position 511: 43,172,550 cycles, program `6ec644e9fba8a85f9bfff762e749d3e58d3653b4abdcfb4c58a9b17fc6bc3e61`.
- **The 8 decode steps together:** fixed 334,183,023 cycles, variable 254,669,679: speedup 1.3122×,
  23.79 % fewer cycles (2,610,804.9 → 1,989,606.9 cycles per token over 128 tokens).
- **Checks:** 381 run, 0 failed.
- **Not verified: the patch digest.** The supplied `variable-attention.patch` was not on the PC. With your
  agreement the experiment used the difference between `c4eb083` and upstream commit `ba01f95` instead; its
  SHA-256 is not the pinned one. See *Missing or not verified*.
- This is an equivalence and cost result. It is **not** a trained batch-16 quality pass.

## What was compared

- Source: two detached worktrees at `c4eb083b782fca8ddf11956154328b18c407e8ca`; one clean (pinned
  software checks with the committed harness), one with the patch applied (this experiment).
- Patch as applied: sha256 fa26cc65db412f066fbf78847534e63a6b367ca78ebcdb6b89bc871c591b4b91, 38637 bytes = git diff --full-index --binary c4eb083b782fca8ddf11956154328b18c407e8ca ba01f9538280360bfe42e2590360f2017d0db543.
- Runner (one for every step, both schedules and the stock program): SHA-256 `cead58fed039fff1249180c136002ea7d5094b51418b051f1ac4e53cc905d0db`,
  parameters {"DRAM_SIZE": "1073741824", "FETCH_BUFFER_ENABLE": "1'b1", "GEMV_ENABLE": "1'b1", "HELPER_SYNTH_MODE": "1", "SFU_SYNTH_MODE": "1", "SYSTOLIC_ARCH_MODE": "1"}, assertions on, `--fast-beats --beat-interval 1`.
  It is byte-identical to the optimized GCC runner of the earlier simulator tests.
- Model: trained GPT-2 124M, checkpoint SHA-256 `e30b0d787e3fa85669b8594801f61a03291455cade9899aa89131c24e6fc5fb8`,
  preset `weight_only_int8_quarot`, batch 16, 512-key window, archived `section4/streams.json`.
- Fixed schedule `CompilerOptions(qkt_vector=True, variable_attention=False)`; variable schedule
  `CompilerOptions(qkt_vector=True, variable_attention=True)`. Compiler event of the variable plan:
  `{"enabled": true, "heads": 2304, "keys": 512, "kind": "variable_attention", "sites": 16128}`. Vector products in the decode program: fixed 2304,
  variable 2304 of 2304.
- Both plans: same weights (yes), same prefill program (yes), same full-width
  decode template (yes), same sizes, scale lookups and layout (differences: 0).
  Data address used by every run: 3,577,312, the largest of the 10 original batch-16 plans.
- The resizing is done per step by the patcher, so it shows in the instructions that ran, not in the template:
  16,128 resizable instructions (av 2304, dequant 2304, key 2304, quant 2304, scale 2304, score 2304, value 2304). Their
  fields were decoded from the instruction stream of every image that ran (table below).

## Cycles per position

| Position | Live keys | 16-key tiles | Fixed cycles | Variable cycles | Fixed / variable | Reduction | Cycles per token, fixed | Cycles per token, variable | Logits and cache identical |
|---|---|---|---|---|---|---|---|---|---|
| 0 (prefill) | – | – | 46,191,466 | 46,191,466 | 1.0000 | 0.00 % | 2,886,966.6 | 2,886,966.6 | yes |
| 1 | 2 | 1 | 40,822,471 | 24,378,055 | 1.6746 | 40.28 % | 2,551,404.4 | 1,523,628.4 | yes |
| 2 | 3 | 1 | 40,827,082 | 24,382,666 | 1.6744 | 40.28 % | 2,551,692.6 | 1,523,916.6 | yes |
| 62 | 63 | 4 | 41,103,576 | 26,268,504 | 1.5647 | 36.09 % | 2,568,973.5 | 1,641,781.5 | yes |
| 63 | 64 | 4 | 41,108,167 | 26,273,095 | 1.5646 | 36.09 % | 2,569,260.4 | 1,642,068.4 | yes |
| 254 | 255 | 16 | 41,988,309 | 33,511,125 | 1.2530 | 20.19 % | 2,624,269.3 | 2,094,445.3 | yes |
| 255 | 256 | 16 | 41,992,904 | 33,515,720 | 1.2529 | 20.19 % | 2,624,556.5 | 2,094,732.5 | yes |
| 510 | 511 | 32 | 43,167,964 | 43,167,964 | 1.0000 | 0.00 % | 2,697,997.8 | 2,697,997.8 | yes |
| 511 | 512 | 32 | 43,172,550 | 43,172,550 | 1.0000 | 0.00 % | 2,698,284.4 | 2,698,284.4 | yes |
| **Decode total (8 steps)** | | | **334,183,023** | **254,669,679** | **1.3122** | **23.79 %** | 2,610,804.9 | 1,989,606.9 | |

The prefill and the stock-program controls are not in the decode total. Total cycles are the design's own cycle
counter read at halt; they are not derived from the vector counters, which the testbench observes separately.

## Vector unit and DMA

| Position | Tiles | Vector dispatches, fixed / variable | Vector busy, fixed | Vector busy, variable | 2,304 × 77 × tiles | DMA read bytes, fixed | DMA read bytes, variable | Read bytes saved | Saved by shortened loads | DMA write bytes, fixed / variable |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 2,304 / 2,304 | 5,677,056 | 177,408 | 177,408 | 299,919,744 | 151,357,824 | 148,561,920 | 148,561,920 | 12,359,680 / 12,359,680 |
| 2 | 1 | 2,304 / 2,304 | 5,677,056 | 177,408 | 177,408 | 299,919,744 | 151,357,824 | 148,561,920 | 148,561,920 | 12,359,680 / 12,359,680 |
| 62 | 4 | 2,304 / 2,304 | 5,677,056 | 709,632 | 709,632 | 299,919,744 | 165,734,784 | 134,184,960 | 134,184,960 | 12,359,680 / 12,359,680 |
| 63 | 4 | 2,304 / 2,304 | 5,677,056 | 709,632 | 709,632 | 299,919,744 | 165,734,784 | 134,184,960 | 134,184,960 | 12,359,680 / 12,359,680 |
| 254 | 16 | 2,304 / 2,304 | 5,677,056 | 2,838,528 | 2,838,528 | 299,919,744 | 223,242,624 | 76,677,120 | 76,677,120 | 12,359,680 / 12,359,680 |
| 255 | 16 | 2,304 / 2,304 | 5,677,056 | 2,838,528 | 2,838,528 | 299,919,744 | 223,242,624 | 76,677,120 | 76,677,120 | 12,359,680 / 12,359,680 |
| 510 | 32 | 2,304 / 2,304 | 5,677,056 | 5,677,056 | 5,677,056 | 299,919,744 | 299,919,744 | 0 | 0 | 12,359,680 / 12,359,680 |
| 511 | 32 | 2,304 / 2,304 | 5,677,056 | 5,677,056 | 5,677,056 | 299,919,744 | 299,919,744 | 0 | 0 | 12,359,680 / 12,359,680 |

“Saved by shortened loads” is computed from the LOAD lengths decoded out of the two instruction streams that
ran; the DMA counter is the simulator's. The fifth and sixth columns compare the measured variable vector
busy cycles with the formula.

### Instruction widths that ran

| Position | Live keys | Schedule | Tile count field (score, quant, dequant, av) | Key and value load length | Scale load length | Resizable instructions differing from the template | Instruction words differing between the schedules | Programs identical |
|---|---|---|---|---|---|---|---|---|
| 1 | 2 | fixed | 31 (= tiles − 1) | 2048 | 64 | 0 | 16,128 of 212,642 | NO |
| 1 | 2 | variable | 0 (= tiles − 1) | 64 | 2 | 16,128 | 16,128 of 212,642 | NO |
| 2 | 3 | fixed | 31 (= tiles − 1) | 2048 | 64 | 0 | 16,128 of 212,642 | NO |
| 2 | 3 | variable | 0 (= tiles − 1) | 64 | 2 | 16,128 | 16,128 of 212,642 | NO |
| 62 | 63 | fixed | 31 (= tiles − 1) | 2048 | 64 | 0 | 16,128 of 212,642 | NO |
| 62 | 63 | variable | 3 (= tiles − 1) | 256 | 8 | 16,128 | 16,128 of 212,642 | NO |
| 63 | 64 | fixed | 31 (= tiles − 1) | 2048 | 64 | 0 | 16,128 of 212,642 | NO |
| 63 | 64 | variable | 3 (= tiles − 1) | 256 | 8 | 16,128 | 16,128 of 212,642 | NO |
| 254 | 255 | fixed | 31 (= tiles − 1) | 2048 | 64 | 0 | 16,128 of 212,642 | NO |
| 254 | 255 | variable | 15 (= tiles − 1) | 1024 | 32 | 16,128 | 16,128 of 212,642 | NO |
| 255 | 256 | fixed | 31 (= tiles − 1) | 2048 | 64 | 0 | 16,128 of 212,642 | NO |
| 255 | 256 | variable | 15 (= tiles − 1) | 1024 | 32 | 16,128 | 16,128 of 212,642 | NO |
| 510 | 511 | fixed | 31 (= tiles − 1) | 2048 | 64 | 0 | 0 of 212,642 | yes |
| 510 | 511 | variable | 31 (= tiles − 1) | 2048 | 64 | 0 | 0 of 212,642 | yes |
| 511 | 512 | fixed | 31 (= tiles − 1) | 2048 | 64 | 0 | 0 of 212,642 | yes |
| 511 | 512 | variable | 31 (= tiles − 1) | 2048 | 64 | 0 | 0 of 212,642 | yes |

## Other counters, host time and memory per step

| Schedule | Position | Array busy | Vector busy | SFU busy | Sync wait DMA | Sync wait array | Sync wait SFU | Fetch stalls | Simulator wall (s) | Simulator CPU (s) | Simulator peak memory (MiB) | Driver Python peak in the block (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed | 0 | 22,317,830 | 0 | 7,984,234 | 13,082,794 | 22,039,383 | 7,943,244 | 1,120,483 | 405.7 | 384.8 | 645 | 6,864 |
| fixed | 1 | 15,915,782 | 5,677,056 | 7,988,842 | 8,424,875 | 21,259,671 | 7,944,420 | 1,172,988 | 354.1 | 335.5 | 645 | 6,864 |
| fixed | 2 | 15,915,782 | 5,677,056 | 7,993,450 | 8,424,878 | 21,259,671 | 7,949,028 | 1,172,988 | 359.4 | 336.5 | 645 | 6,864 |
| fixed | 62 | 15,915,782 | 5,677,056 | 8,269,930 | 8,424,892 | 21,259,671 | 8,225,508 | 1,172,988 | 368.0 | 341.5 | 645* | 6,865 |
| fixed | 63 | 15,915,782 | 5,677,056 | 8,274,538 | 8,424,875 | 21,259,671 | 8,230,116 | 1,172,988 | 355.9 | 342.5 | 645* | 6,865 |
| fixed | 254 | 15,915,782 | 5,677,056 | 9,154,666 | 8,424,889 | 21,259,671 | 9,110,244 | 1,172,988 | 351.0 | 350.6 | 645 | 6,862 |
| fixed | 255 | 15,915,782 | 5,677,056 | 9,159,274 | 8,424,876 | 21,259,671 | 9,114,852 | 1,172,988 | 345.7 | 345.3 | 645 | 6,862 |
| fixed | 510 | 15,915,782 | 5,677,056 | 10,334,314 | 8,424,896 | 21,259,671 | 10,289,892 | 1,172,988 | 362.2 | 359.6 | 645 | 6,863 |
| fixed | 511 | 15,915,782 | 5,677,056 | 10,338,922 | 8,424,874 | 21,259,671 | 10,294,500 | 1,172,988 | 358.7 | 358.3 | 645 | 6,863 |
| variable | 0 | 22,317,830 | 0 | 7,984,234 | 13,082,794 | 22,039,383 | 7,943,244 | 1,120,483 | 389.3 | 388.9 | 645 | 6,868 |
| variable | 1 | 11,058,950 | 177,408 | 7,417,450 | 3,073,259 | 11,146,071 | 7,373,028 | 766,524 | 207.4 | 207.0 | 645 | 6,868 |
| variable | 2 | 11,058,950 | 177,408 | 7,422,058 | 3,073,262 | 11,146,071 | 7,377,636 | 766,524 | 207.7 | 207.3 | 645 | 6,868 |
| variable | 62 | 11,528,966 | 709,632 | 7,753,834 | 3,578,428 | 11,976,471 | 7,709,412 | 983,676 | 221.9 | 221.5 | 645* | 6,868 |
| variable | 63 | 11,528,966 | 709,632 | 7,758,442 | 3,578,411 | 11,976,471 | 7,714,020 | 983,676 | 220.1 | 219.8 | 645* | 6,868 |
| variable | 254 | 13,409,030 | 2,838,528 | 8,859,754 | 5,655,481 | 15,914,391 | 8,815,332 | 1,105,404 | 302.1 | 279.9 | 645 | 6,866 |
| variable | 255 | 13,409,030 | 2,838,528 | 8,864,362 | 5,655,468 | 15,914,391 | 8,819,940 | 1,105,404 | 285.8 | 276.8 | 645 | 6,866 |
| variable | 510 | 15,915,782 | 5,677,056 | 10,334,314 | 8,424,896 | 21,259,671 | 10,289,892 | 1,172,988 | 358.7 | 358.3 | 645 | 6,866 |
| variable | 511 | 15,915,782 | 5,677,056 | 10,338,922 | 8,424,874 | 21,259,671 | 10,294,500 | 1,172,988 | 360.1 | 359.8 | 645 | 6,866 |
| stock | 0 | 22,317,830 | 0 | 7,984,234 | 13,082,794 | 22,039,383 | 7,943,244 | 1,120,483 | 389.3 | 388.8 | 645 | 6,864 |
| stock | 1 | 22,317,830 | 0 | 7,988,842 | 13,356,623 | 22,039,383 | 7,947,852 | 1,130,472 | 388.0 | 387.4 | 645 | 6,864 |
| stock | 2 | 22,317,830 | 0 | 7,993,450 | 13,356,626 | 22,039,383 | 7,952,460 | 1,130,472 | 387.5 | 387.1 | 645 | 6,864 |

“stock” is the stock array program on the same runner (see below). Every column, with DMA bytes, retired
instructions and the GELU diagnostic, is in `results/steps.csv`.

Simulator peak memory is the kernel's high-water mark of the simulator process (`VmHWM`), read from outside the
wrapper twice a second. Values marked * are for block 1, which ran before that sampler was started: they are the
largest resident size the supervisor sampled for the simulator during the block's job, one value for both of its
steps.
The wrapper's own figure (`ru_maxrss` of the child, in `records/observed`) is not used: on Linux it also carries
the memory of the forking driver process and overstated the simulator eight to ten times (5,053 to 6,577 MiB). The driver's Python process,
which holds the model, the program image and the caches, is the larger of the two at every step.

Simulator wall time over the eight decode steps: fixed 2,855 s, variable 2,164 s (CPU 2,770 s and 2,130 s). This is host time on a shared PC, where single runs differ by 10 to 40 %.

## Output hashes

| Position | Logits SHA-256 (fixed = variable) | KV cache SHA-256 (fixed = variable) | Program, fixed | Program, variable |
|---|---|---|---|---|
| 0 | `8e79a1a80842085d…` | `512c06af7a518daa…` | `ed67c52c34a2402e…` | `ed67c52c34a2402e…` |
| 1 | `a5d61f064de1ac1a…` | `68f39e4b5ea7f15d…` | `4919da361e4f72b5…` | `b3174bee0fcab079…` |
| 2 | `355cc40c48da829d…` | `87a5b6e69b575236…` | `582e400fb04e48fd…` | `e8530771e29a9749…` |
| 62 | `f39221c17f4c6261…` | `7eac22850c17ff6c…` | `45a6420ddb2bd368…` | `d96b082207ee21ea…` |
| 63 | `c3f5aece9658f13a…` | `8a93f1be5dc97150…` | `09a11e7061a24e21…` | `b9222017ec0a0414…` |
| 254 | `229607835e3a84e9…` | `739e452180af7698…` | `3153e4f58162ea62…` | `6ca5331cca368786…` |
| 255 | `a254fc49c367d0f6…` | `fc92a5f169779acc…` | `4a8f360b62603156…` | `eb7f800496537538…` |
| 510 | `6cbde294932213a8…` | `276cde65d02fdb07…` | `1d0e203bd7c7f263…` | `1d0e203bd7c7f263…` |
| 511 | `c964c50ef2b84f94…` | `be2cc422f0fef9e5…` | `6ec644e9fba8a85f…` | `6ec644e9fba8a85f…` |

Full digests are in `results/steps.csv`. The comparison itself was made on the stored bytes, not on digests.

## Acceptance checks

| Check | Checks run | Failed |
|---|---|---|
| Every step halted, without fault, timeout or violation | 21 | 0 |
| Finite logits in every step | 21 | 0 |
| Driver's passed flag for every step and block record; records written by the archived driver | 30 | 0 |
| Stored outputs are the ones the driver recorded (digests of logits, cache, data image, program) | 21 | 0 |
| Output sizes, data address and tokens of every step | 63 | 0 |
| Weights region unchanged by every run | 21 | 0 |
| Logits identical between the schedules, every position | 9 | 0 |
| Complete KV cache identical between the schedules, every position | 9 | 0 |
| Same input cache, input source, tokens and weights in both schedules | 36 | 0 |
| Same plain-software outputs for both schedules' programs | 9 | 0 |
| Cache continuity: each step's input is the software checkpoint or the schedule's own previous hardware cache | 21 | 0 |
| Prefill: identical programs, no vector work, same counters | 2 | 0 |
| Variable schedule ran at the width the live keys need; fixed schedule at full width | 16 | 0 |
| Instruction words differ only at resizable instructions; programs identical exactly at the full window | 16 | 0 |
| 2,304 vector dispatches in every decode step, both schedules | 8 | 0 |
| Fixed vector busy cycles 5,677,056 in every decode step | 8 | 0 |
| Variable vector busy cycles = 2,304 × 77 × tiles (stated value, and proportionality to the tiles) | 16 | 0 |
| DMA read bytes saved equal the shortened loads | 8 | 0 |
| Programs and counters identical at the full window (510, 511) | 4 | 0 |
| 64 live keys: 709,632 vector busy cycles and 134,184,960 fewer DMA read bytes | 1 | 0 |
| Position 511 of the fixed control: program SHA-256 and 43,172,550 cycles | 1 | 0 |
| Fixed decode total 334,183,023 cycles, equal to the archived table's | 1 | 0 |
| Fixed control equals the archived table and block records | 2 | 0 |
| Fixed and stock plans, stock program and outputs, software history: equal to the archive | 4 | 0 |
| Original data address 3,577,312: largest default of the ten original plans, covers every schedule | 2 | 0 |
| Stock program on the same runner: same input, logits and cache as the fixed schedule, no vector work; a record for every position off the software history | 16 | 0 |
| Coverage: same positions in both schedules, nine each, positions 63 and 511 run, eight decode steps | 5 | 0 |
| One runner for every step: vector unit explicit, synthesizable helper and SFU, fetch buffer | 2 | 0 |
| Plans: options, compiler event, every decode product on the vector unit, same weights and prefill, equal apart from the templates | 6 | 0 |
| Software history complete, with negative control, same model and weights, made with the stock program of this tree | 2 | 0 |
| **All** | **381** | **0** |

The verifier was tried beforehand on the driver's small synthetic model, and on a copy of that run with one
logits bit and one cache bit changed: it rejected the copy and named both values (`selftest/`).

The archived driver's own summary of the same step records (`results/driver_summary/`) compares 9 positions
across the schedules and finds 0 with differing logits or cache. Its totals per schedule include the prefill step
(fixed 380,374,489 cycles over 9 steps, variable 300,861,145 over 9), so they are not the eight-step decode totals above.

## Stock program controls

Positions whose hardware input is not on the software history: 1, 2. For these the software
history cannot be the reference, so the stock array program was run on the same vector-capable runner
(`--runner-role on`) from the same start.

| Position | Stock cycles | Vector dispatches | Same input cache as fixed | Logits identical to fixed | Cache identical to fixed |
|---|---|---|---|---|---|
| 0 | 46,191,466 | 0 | yes | yes | yes |
| 1 | 46,481,263 | 0 | yes | yes | yes |
| 2 | 46,485,874 | 0 | yes | yes | yes |

Against the archived stock rows (made on the runner without the vector unit): program and outputs equal: yes; no column differs.

## Plain software differences (original GELU diagnostic)

Hardware against the plain software run of the same program. These are recorded apart from the schedule
comparison; no such band applies between the two hardware schedules, which had to be equal and were compared
byte for byte.

| Schedule | Position | Driver's verdict | GELU words differing | Largest GELU difference (FP16 units) | Logits words differing | Largest logits difference (FP16 units) | Rows with another top-1 | Cache bytes differing |
|---|---|---|---|---|---|---|---|---|
| b16_vector | 0 | within the GELU band: logits or cache differ from the plain software run | 6,802 | 3 | 50,257 | 57 | 1 | 13,186 |
| b16_vector | 1 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 837 | 3 | 0 | 0 | 0 | 0 |
| b16_vector | 2 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,158 | 3 | 0 | 0 | 0 | 0 |
| b16_vector | 62 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,440 | 3 | 0 | 0 | 0 | 0 |
| b16_vector | 63 | within the GELU band: logits or cache differ from the plain software run | 1,504 | 3 | 730,832 | 65 | 1 | 33,805 |
| b16_vector | 254 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,579 | 3 | 0 | 0 | 0 | 0 |
| b16_vector | 255 | within the GELU band: logits or cache differ from the plain software run | 1,385 | 3 | 758,364 | 24 | 0 | 10,316 |
| b16_vector | 510 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,586 | 3 | 0 | 0 | 0 | 0 |
| b16_vector | 511 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,700 | 3 | 0 | 0 | 0 | 0 |
| b16_array@on | 0 | within the GELU band: logits or cache differ from the plain software run | 6,802 | 3 | 50,257 | 57 | 1 | 13,186 |
| b16_array@on | 1 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 837 | 3 | 0 | 0 | 0 | 0 |
| b16_array@on | 2 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,158 | 3 | 0 | 0 | 0 | 0 |
| b16_variable | 0 | within the GELU band: logits or cache differ from the plain software run | 6,802 | 3 | 50,257 | 57 | 1 | 13,186 |
| b16_variable | 1 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 837 | 3 | 0 | 0 | 0 | 0 |
| b16_variable | 2 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,158 | 3 | 0 | 0 | 0 | 0 |
| b16_variable | 62 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,440 | 3 | 0 | 0 | 0 | 0 |
| b16_variable | 63 | within the GELU band: logits or cache differ from the plain software run | 1,504 | 3 | 730,832 | 65 | 1 | 33,805 |
| b16_variable | 254 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,579 | 3 | 0 | 0 | 0 | 0 |
| b16_variable | 255 | within the GELU band: logits or cache differ from the plain software run | 1,385 | 3 | 758,364 | 24 | 0 | 10,316 |
| b16_variable | 510 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,586 | 3 | 0 | 0 | 0 | 0 |
| b16_variable | 511 | within the GELU band: logits and cache equal the plain software run; scratch tensors differ | 1,700 | 3 | 0 | 0 | 0 | 0 |

## Controls against the archived run

- Fixed schedule against archived `section4/summary/steps.csv` (SHA-256 `69f252ceca7dbbecfa79bed2a723c95acc41c325ff0dfa08f49447e5dbe6425b`): 9 rows,
  41 columns each, 0 differences. Not compared: hardware_seconds, software_seconds, tag.
- Block records against the full first package: 5 compared, differing: none (host times, host memory and runner identity left out).
- plan b16 vector equals archived: yes.
- plan b16 array equals archived: yes.
- software history equals archived: yes.
- Fixed decode total: measured 334,183,023; archived table 334,183,023.
- Position 511, fixed: measured program `6ec644e9fba8a85f9bfff762e749d3e58d3653b4abdcfb4c58a9b17fc6bc3e61`, 43,172,550 cycles; control `6ec644e9fba8a85f…`, 43,172,550.
- 64 live keys: measured variable vector busy 709,632 (control 709,632); DMA read bytes saved 134,184,960 (control 134,184,960).

## Kept replay

The program image of the variable schedule at position 63 was kept (668,224,208 bytes, SHA-256
`b9222017ec0a0414b5e49537bf177e82e2efef16d30b05743fd988f0be63f152`) with its data dump, runner summary, layout and command. It was run a second
time directly on the runner, outside the driver and the wrapper: 26,273,095 cycles (first run 26,273,095), 709,632 vector busy cycles,
0 of 24 summary fields differing, data dump identical (220 s, 645 MiB).

## Earlier simulator tests

Their work directory was scratch and was removed after its reports were preserved; the reports are in
`previous/reports/`, with the checks made on them in `previous/SUMMARY.md` and `previous/summary.json`.

| Build | Kind | Position 511, wall seconds (5 samples) | Median | Fastest | Simulator peak memory (MiB) |
|---|---|---|---|---|---|
| `parent-gcc` | original | 381.1, 375.8, 528.9, 400.3, 361.8 | 381.1 | 361.8 | 3,200 |
| `new-gcc` | optimized | 370.5, 365.0, 425.8, 362.7, 356.1 | 365.0 | 356.1 | 645 |
| `new-clang` | optimized, Clang | 308.1, 310.0, 343.7, 312.3, 302.3 | 310.0 | 302.3 | 644 |
| `new-clang-O2` | optimized, Clang, the PGO build's flags without a profile (control) | 307.7, 324.6, 334.6, 307.3, 302.3 | 307.7 | 302.3 | 644 |
| `new-clang-pgo` | optimized, Clang, profile-guided (trained on the README's small program) | 308.4, 270.7, 288.8, 266.8, 266.9 | 270.7 | 266.8 | 645 |
| `new-clang-pgo-vector` | optimized, Clang, profile-guided (trained on a small vector program) | 272.3, 272.8, 317.2, 268.8, 268.5 | 272.3 | 268.5 | 644 |

- `replay.json` (hardware, passed): 3 steps, cycles 32,378,793, 34,166,338, 34,166,625, equal to the historical
  controls; exit status 0; 2 hardware-to-hardware cache links. Whole job on the optimized GCC build: 805 s,
  peak memory 850 MiB for its processes together (simulator 364, Python 486).
  On the original GCC build: 827 s, 2,696 MiB together (simulator 1,790, Python 1,599;
  the two peaks were not at the same moment). Not run on Clang or profile-guided builds (missing).
- `vector.json` (hardware, passed): position 511 program `6ec644e9fba8a85f…`, 43,172,550 cycles,
  2,304 dispatches, 5,677,056 vector busy cycles; job 794 s.
- `time.json` (18 samples) and `time_more.json` (custom output name, 12 samples): all 30 runs gave
  the reference data dump and counters.
- The two `*_software.json` reports passed but are software only; they do not establish a hardware pass.
- Missing: no Clang or profile-guided build of the original simulator, no profile-guided GCC build.

## Resources

- Disk limit 8,000,000,000 bytes for this PC, counted as scratch + results folder + 76,511,298 bytes already on
  disk from the earlier runs of this project (the three earlier results packages, 49,917,952 + 11,104,256 +
  9,871,360, and 5,617,730 of older ignored files in the checkout). Largest sampled value: **5,256,169,538 bytes**. No job was stopped by the supervisor.
- Largest memory of one job (all its processes): **6,869 MiB** (`27_block0_variable`).
- One heavy job at a time, each pinned to one performance core, one build worker.
- Final state: scratch emptied, both worktrees removed, the main checkout unchanged at `c4eb083` on `main` and clean (`origin/main` only fetched). The results folder holds 2,448,617,472 bytes without the ZIP (kept replay 1,337,540,608, stored outputs and records 1,108,803,584); with the earlier 76,511,298 bytes that is **2,525,128,770 of 8,000,000,000**.

| Job | Exit | Wall (s) | Peak memory (MiB) | Largest process | Disk after (bytes) | Disk peak sampled (bytes) |
|---|---|---|---|---|---|---|
| `01_weights` | 0 | 28.0 | 1,321 | python 1,318 | 620,730,434 | 1,666,840,642 |
| `02_build` | 0 | 66.6 | 591 | cc1plus 298 | 810,068,034 | 810,068,034 |
| `03_pinned_export` | 0 | 420.7 | 3,758 | python 3,758 | 1,380,362,306 | 1,380,362,306 |
| `05_command_block` | 0 | 6.1 | 599 | python 595 | 1,249,876,034 | 1,249,876,034 |
| `06_selftest_tiny` | 0 | 30.0 | 104 | python 93 | 2,035,308,610 | 2,035,308,610 |
| `04_pinned_vector_software` | 0 | 1,629.8 | 5,703 | python 5,703 | 2,257,274,946 | 2,383,079,490 |
| `06b_selftest_tiny` | 0 | 29.7 | 102 | python 90 | 2,085,640,258 | 2,085,640,258 |
| `06c_selftest_tiny` | 0 | 30.1 | 102 | python 91 | 2,200,049,730 | 2,200,049,730 |
| `11_prepare_plans` | 0 | 48.3 | 3,577 | python 3,574 | 2,258,581,570 | 2,258,581,570 |
| `20_block1_vector` | 0 | 770.8 | 6,865 | python 6,865 | 1,738,291,266 | 2,384,775,234 |
| `21_block1_variable` | 0 | 483.9 | 6,868 | python 6,868 | 3,113,658,434 | 3,113,658,434 |
| `22b_early_verify` | 1 | 2.6 | 1,038 | python 1,034 | 3,113,752,642 | 3,113,752,642 |
| `22_block3_vector` | 0 | 769.1 | 6,495 | python 6,495 | 3,368,917,058 | 4,450,179,138 |
| `23_block3_variable` | 0 | 766.9 | 6,846 | python 6,846 | 3,624,069,186 | 4,164,638,786 |
| `24_block2_vector` | 0 | 742.2 | 6,652 | python 6,652 | 3,755,690,050 | 4,357,650,498 |
| `25_block2_variable` | 0 | 633.8 | 6,472 | python 6,472 | 3,887,315,010 | 4,489,275,458 |
| `26_block0_vector` | 0 | 1,186.4 | 6,853 | python 6,853 | 3,898,705,986 | 4,562,966,594 |
| `27_block0_variable` | 0 | 860.8 | 6,869 | python 6,869 | 3,910,092,866 | 5,240,891,458 |
| `28_block0_array_on` | 0 | 1,226.7 | 6,751 | python 6,751 | 3,921,479,746 | 5,256,169,538 |
| `29_verify` | 0 | 13.3 | 6,206 | python 6,203 | 3,921,659,970 | 3,921,659,970 |
| `45_replay_kept` | 0 | 220.5 | 661 | Vtaccel_top 645 | 3,921,688,642 | 3,921,688,642 |
| `29b_verify` | 0 | 13.2 | 6,187 | python 6,183 | 3,921,905,730 | 3,921,905,730 |
| `06d_selftest_tiny` | 0 | 28.6 | 113 | python 106 | 3,921,918,018 | 3,921,918,018 |
| `29c_reverify_moved` | 0 | 12.7 | 6,256 | python 6,256 | 3,957,131,330 | 3,957,131,330 |

`22b_early_verify` exited 1 by design: it verified block 1 alone, before the other blocks existed, so the checks
that need all nine positions failed there (`results/early_block1/`). The complete verification is `29b_verify`;
`29_verify` is the same verification before the check labels were reworded (same results).

## Missing or not verified

1. **Patch digest.** The task pins the supplied `variable-attention.patch` at SHA-256
   `2ac7a9670ee6237d854a29dbf6f9edffed7ecdfd3fadd2d1ddca91b91d43f6c3`. That file was not on the PC, so the `sha256sum -c` line of the
   command block failed (`setup/command_block_1.log`). The experiment applied the difference between `c4eb083`
   and upstream commit `ba01f95` (`patch/variable-attention.as-applied.patch`, SHA-256 in `setup/patch_identity.txt`),
   as agreed. `git apply --check`, `git apply`, `git diff --check` and the file test passed, the reference manifest
   verified 74 files and the two pytest modules passed (40 tests). The patched tree is exactly the upstream
   commit's tree: git tree `e7b2df36c72778c73d1e75d78ae780673122bf61` (`setup/patched_tree_hash.txt`). The part
   of the patch that was pasted into the conversation (the README change) equals the commit's. Whether the
   supplied patch equals the commit in every file is not known. To settle it on the Mac: apply the supplied
   patch to a clean `c4eb083`, then `git add -A && git write-tree`, or `sha256sum -c setup/patched_files.sha256`.
   If either agrees, these results are the supplied patch's results.
2. **No quality claim.** Equal outputs of two schedules do not show trained batch-16 quality. The plain
   software differences are listed above as a diagnostic only.
3. **Earlier simulator tests.** No Clang or profile-guided build of the original simulator and no
   profile-guided GCC build exist; the three-step replay ran on the two GCC builds only. The old work directory
   was removed after its reports were preserved, so `custom timing output name` is known from the kept report
   `time_more.json`, not from the directory itself.
4. **Stock program rows.** The archived stock rows were measured on the runner built without the vector unit.
   Here the stock program ran on the vector-capable runner, as the task allows, so only its program and outputs
   were required to equal the archive.
5. **Incomplete work:** none. Every planned block and check ran.

## In this package

| Path | Content |
|---|---|
| `REPORT.md`, `COMMANDS.md` | this report; the exact commands |
| `results/steps.csv` | one row per step and schedule (fixed, variable, stock): all counters, host time and memory, hashes |
| `results/comparison.json` | every check with its result, the per-position comparison, totals |
| `results/driver_summary/` | the archived driver's own summary of this run (table, totals, cross-schedule checks) |
| `results/early_block1/` | the early result after block 1 alone (incomplete by design) |
| `records/` | plans, the table of resizable instructions, step and attempt records, runner summaries, per-step observations, software history record, model setup records, kept-replay record; token ids replaced by digests |
| `wrapper/va.py`, `wrapper/va_verify.py` | the external wrapper around the archived driver, and the independent verifier |
| `scripts/` | the stage scripts as run, machine paths replaced by placeholders |
| `setup/` | command block log, patch identity, patched tree comparison and file hashes |
| `patch/` | the patch as applied |
| `selftest/` | wrapper and verifier on the small synthetic model, with the negative control |
| `previous/` | the earlier simulator-test reports, the checks made on them, per-build times and memory |
| `host/` | tool versions, revisions, hashes of driver, streams, table, wrapper, checkpoint and runner |
| `resources/` | supervisor ledger, run records and job logs: time, memory and disk of every job |
| `SHA256SUMS` | digest of every file |

Left out: weights, program images, data dumps, stored logits and caches, token ids, machine paths. One replay
(the variable schedule at position 63) is kept on the PC, in `kept_replay/` of the results folder that also holds
the ZIP.

Kept on the PC next to the ZIP, not inside it:

- `kept_replay/` (1,337,485,319 bytes): the kept program image, its data dump, runner summary, layout and
  command, the summary of the second run, and the runner binary.
- `work/` (1,108,004,631 bytes): the stored logits, compressed caches and instruction streams of all 21 steps,
  the plans, step and attempt records, the software history and the verifications. The verifier was run
  again on this folder after the move and wrote the same `comparison.json` and `steps.csv`, byte for byte
  (`29c_reverify_moved`), so the comparison can be repeated without the simulator.

Reproducible scratch (the two worktrees, the build tree, the checkpoint copy, the exported model and the
self-test) was removed before this report was written (`host/final_state.txt`). The staging folder of this
package, about 15 MB, is deleted once the ZIP is written.
