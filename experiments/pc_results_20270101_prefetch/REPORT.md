# Key prefetch with vector/DMA overlap on trained GPT-2 124M: serial and prefetch schedules

Validation of commit `8ef7c15b56101f9c243d65c3123f749dc42b63b2` on the Linux PC,
2027-01-01. Everything stayed local: nothing was committed or pushed, and no patch was requested or applied.
Chip cycles below are counters of the simulated design and do not depend on the host. Simulator wall time and
memory are this shared PC's and are reported separately; they say nothing about the chip.

## Answers

- **Serial control reproduced.** 64 keys: 26,273,095 cycles (required 26,273,095); 512 keys: 43,172,550 (required 43,172,550);
  8 decode steps: 254,669,679 (required for eight: 254,669,679). At 9 of 9 positions the serial program, its logits, cache, data image and every
  simulator counter equal the earlier variable-attention run, which used another simulator build.
- **The two schedules matched.** At all 9 positions (the prefill and 8 decode steps) the stored
  logits rows and the complete KV cache of the prefetch schedule are byte-for-byte those of the serial schedule:
  6,483,153 logits words and 2,717,908,992 cache bytes compared, no difference. The whole data image is
  also identical at 9 of 9 positions.
- **64 keys (position 63):** 26,273,095 cycles serial, 25,754,695 with key prefetch: 518,400 fewer (1.973 %),
  speedup 1.0201×; 499,200 cycles with the vector unit and the DMA busy together (serial: 0).
- **512 keys (position 511):** 43,172,550 cycles serial, 39,200,070 with key prefetch: 3,972,480 fewer (9.201 %),
  speedup 1.1013×; 3,953,280 cycles with the vector unit and the DMA busy together (serial: 0).
- **The 8 decode steps together:** serial 254,669,679 cycles, prefetch 241,402,479: 13,267,200 fewer (5.210 %),
  speedup 1.0550×, 13,117,440 overlap cycles. Projected over these 128 tokens: 12.565 → 13.256 tokens/s at 25 MHz; 16.754 → 17.674 tokens/s at 33.333 MHz.
- **Work unchanged: yes.** DMA traffic (bytes, beats and bursts, read and write), SRAM accesses, retired
  instructions, busy cycles of the array, vector unit, helper and SFU, vector dispatches and array steps are
  identical in both schedules at every position. Only waiting changed.
- **Host cost (this PC, not the chip):** simulator peak memory 645 MiB (676,175,872 to 676,311,040 bytes over the
  18 runs); largest whole job, with the driver's Python, 6,853 MiB. Simulator wall time for the eight decode
  steps: 2,218 s serial, 2,195 s prefetch, on a shared machine.
- **Checks:** 510 run, 0 failed.
- This is an equivalence and cost result on simulated cycles. It is **not** a trained batch-16 quality pass and
  not a timing result: the tokens/s figures assume the clock, they do not show that the design meets it.

## What was compared

- Source: one detached worktree at the commit under test, clean before and after the runs
  (0 changed or untracked files). Tree `b481665ee6e81716666f74e42a7890f56cbcad3d`.
- Simulator (one binary for every step of both schedules and the stock program): SHA-256 `276076f6a5115f7c8a88433adefa1e49e2ed611dc81c7ead72c10c780e3bf326`,
  parameters {"DRAM_SIZE": "1073741824", "FETCH_BUFFER_ENABLE": "1'b1", "GEMV_ENABLE": "1'b1", "HELPER_SYNTH_MODE": "1", "SFU_SYNTH_MODE": "1", "SYSTOLIC_ARCH_MODE": "1"},
  built fresh from that commit with one build worker; run with `--fast-beats --beat-interval 1`.
  - verilator arguments: -GGEMV_ENABLE=1'b1 --timing --x-assign --x-initial -DSFU_SYNTH_NO_DPI -GSYSTOLIC_ARCH_MODE=1 -GSFU_SYNTH_MODE=1 -GHELPER_SYNTH_MODE=1 -GFETCH_BUFFER_ENABLE=1'b1 -GDRAM_SIZE=1073741824 --top-module --assert -CFLAGS -O2 
  - assertion file compiled in: 2 reference(s) in the build's file list
  - assertion properties in that file: 63
  - key prefetch assertions present: a_gemv_exclusive a_gemv_launch a_key_prefetch a_key_prefetch_write a_vector_key_read 
  - in the binary that ran: assertion failure messages compiled in: 59
  - in the binary that ran: of the commit's five new assertions, names found in those messages: a_gemv_exclusive a_gemv_launch a_key_prefetch a_key_prefetch_write a_vector_key_read 
- Assertions: `--assert` with `assertions/taccel_sva.sv` bound to the top module. No run printed an assertion
  or error message and every run ended with exit status 0 (checked per step). The checker's own bench, built
  with the same Verilator, passed its scenarios and its canary (an assertion that must stop the run did).
- Model: trained GPT-2 124M, checkpoint SHA-256 `e30b0d787e3fa85669b8594801f61a03291455cade9899aa89131c24e6fc5fb8`, preset
  `weight_only_int8_quarot`, batch 16, 512-key capacity, archived `section4/streams.json`.
  Rotated and calibrated payload `5905935c146cd773a937cc5016a86d5348992c550de5a359986a31eef63d94e7`,
  scales `6cbefff561b16db9c1628f72c27adda3e72d2ae2f2b5373dbbf02454d67b8f4a`: made by the archived driver's own setup in this tree and equal to
  the record kept by the variable-attention validation.
- Serial schedule: `CompilerOptions(key_prefetch=False, qkt_vector=True, variable_attention=True)`.
  Prefetch schedule: `CompilerOptions(key_prefetch=True, qkt_vector=True, variable_attention=True)`.
  Options differing between the two compiles: key_prefetch.
- Compiler's account of the prefetch plan: 384 packed groups, all 384 with a second key slot of
  32,768 bytes, 1,920 of 2,304 head products prefetched (every head but the first of its group). No group fell back to the serial order.
  Serial plan: 0 key-prefetch events.
- Identical in both plans: weights (yes), prefill program (yes), sizes, scale lookups,
  layout and default data address (differences: 0). The decode programs differ (yes), as they must.
  Data address used by every run: 3,577,312.
- Identical inputs: the same software checkpoints (cache before positions 62, 254 and 510, and the empty cache
  at position 0) start each block in both schedules; inside a block each schedule continues from its own
  hardware cache, and those caches are byte-identical between the schedules.

## Serial control

| Control | Required | Measured | Equal |
|---|---:|---:|---|
| 64 keys (position 63), cycles | 26,273,095 | 26,273,095 | yes |
| 512 keys (position 511), cycles | 43,172,550 | 43,172,550 | yes |
| Eight decode steps, cycles | 254,669,679 | 254,669,679 | yes |

Against the variable schedule of the earlier validation (commit `ba01f95`, simulator `cead58fed039fff1…`), position by position:

| Position | Cycles earlier | Cycles now | Same program | Same logits | Same cache | Same data image | Simulator summary fields differing |
|---:|---:|---:|---|---|---|---|---:|
| 0 | 46,191,466 | 46,191,466 | yes | yes | yes | yes | 0 of 25 |
| 1 | 24,378,055 | 24,378,055 | yes | yes | yes | yes | 0 of 25 |
| 2 | 24,382,666 | 24,382,666 | yes | yes | yes | yes | 0 of 25 |
| 62 | 26,268,504 | 26,268,504 | yes | yes | yes | yes | 0 of 25 |
| 63 | 26,273,095 | 26,273,095 | yes | yes | yes | yes | 0 of 25 |
| 254 | 33,511,125 | 33,511,125 | yes | yes | yes | yes | 0 of 25 |
| 255 | 33,515,720 | 33,515,720 | yes | yes | yes | yes | 0 of 25 |
| 510 | 43,167,964 | 43,167,964 | yes | yes | yes | yes | 0 of 25 |
| 511 | 43,172,550 | 43,172,550 | yes | yes | yes | yes | 0 of 25 |

Serial plan of this tree against the earlier variable plan: same programs, weights, scales and model (yes). With `key_prefetch=False` the
compiler of the new commit emits the earlier program unchanged, and the new RTL runs it with unchanged counters.

First hardware run on the new simulator, before any compile: the one program image kept by the earlier validation
(serial, position 63, 668,224,208 bytes, `b9222017ec0a0414…`) run directly, outside driver and wrapper:
26,273,095 cycles (earlier 26,273,095), data dump `fd13f58598158ad6…` identical (yes), 24 summary fields compared,
0 differing, overlap counter 0, no simulator output.

## Cycles per position

| Position | Live keys | Tiles | Serial cycles | Prefetch cycles | Cycles saved | Reduction | Speedup | Overlap cycles | Overlap / vector busy | Saved / overlap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (prefill) | – | – | 46,191,466 | 46,191,466 | 0 | – | – | 0 | – | – |
| 1 | 2 | 1 | 24,378,055 | 24,234,055 | 144,000 | 0.591 % | 1.0059× | 126,720 | 71.4 % | 1.136 |
| 2 | 3 | 1 | 24,382,666 | 24,238,666 | 144,000 | 0.591 % | 1.0059× | 126,720 | 71.4 % | 1.136 |
| 62 | 63 | 4 | 26,268,504 | 25,750,104 | 518,400 | 1.973 % | 1.0201× | 499,200 | 70.3 % | 1.038 |
| 63 | 64 | 4 | 26,273,095 | 25,754,695 | 518,400 | 1.973 % | 1.0201× | 499,200 | 70.3 % | 1.038 |
| 254 | 255 | 16 | 33,511,125 | 31,512,405 | 1,998,720 | 5.964 % | 1.0634× | 1,979,520 | 69.7 % | 1.010 |
| 255 | 256 | 16 | 33,515,720 | 31,517,000 | 1,998,720 | 5.964 % | 1.0634× | 1,979,520 | 69.7 % | 1.010 |
| 510 | 511 | 32 | 43,167,964 | 39,195,484 | 3,972,480 | 9.202 % | 1.1014× | 3,953,280 | 69.6 % | 1.005 |
| 511 | 512 | 32 | 43,172,550 | 39,200,070 | 3,972,480 | 9.201 % | 1.1013× | 3,953,280 | 69.6 % | 1.005 |
| **8 decode steps** | | | **254,669,679** | **241,402,479** | **13,267,200** | **5.210 %** | **1.0550×** | **13,117,440** | 69.8 % | 1.011 |

Overlap cycles are the simulator's `vector_dma_overlap_cycles`: cycles in which the vector unit and the DMA engine
were busy together, read from the raw summary of each run (the simulator leaves the field out when it is zero;
it is absent in every serial run and in both prefill runs). The prefill step runs the same program in both
schedules and has no vector work.

Per moved key load (the prefetch stream moves the same number of loads at every position):

| Position | Live keys | Moved key loads | Key load, 16-byte beats | Vector product, cycles | Overlap per moved load | Saved per moved load |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 1,920 | 64 | 77 | 66.00 | 75.00 |
| 2 | 3 | 1,920 | 64 | 77 | 66.00 | 75.00 |
| 62 | 63 | 1,920 | 256 | 308 | 260.00 | 270.00 |
| 63 | 64 | 1,920 | 256 | 308 | 260.00 | 270.00 |
| 254 | 255 | 1,920 | 1,024 | 1,232 | 1,031.00 | 1,041.00 |
| 255 | 256 | 1,920 | 1,024 | 1,232 | 1,031.00 | 1,041.00 |
| 510 | 511 | 1,920 | 2,048 | 2,464 | 2,059.00 | 2,069.00 |
| 511 | 512 | 1,920 | 2,048 | 2,464 | 2,059.00 | 2,069.00 |

The key load of one head (tiles × 16 keys × 64 bytes) takes fewer cycles than the vector product it is issued under
(77 cycles per tile) at every measured length, and the overlap per moved load is the load's beats plus a few
cycles: the moved loads run entirely under the product. The cycles saved per moved load are the overlap plus 9
or 10 more.

Two identities in the counters (the values are in the waiting table under "Memory traffic, instruction counts and
vector computation"):

- The rise of `dma_sys_cobusy` (DMA busy together with the array or the vector unit) equals the overlap counter
  exactly at 8 of 8 decode positions.
- The drop of the SYNC wait for the vector unit equals the cycles saved exactly at 6 of 8 decode positions (positions 62, 63, 254, 255, 510, 511);
  at position 1 it is 142,080 of 144,000, position 2 it is 142,080 of 144,000. The SYNC wait for DMA is unchanged at 8 of 8.

## Projected tokens per second

Batch 16: 16 tokens per decode step, so tokens/s = 16 × clock / cycles of the step; for the decode steps together,
128 tokens × clock / total cycles. 33.333 MHz is taken literally as 33,333,000 Hz. These are simulated
cycles at one 16-byte memory beat per cycle and an assumed clock; no timing closure is claimed.

| Position | Live keys | Serial at 25 MHz | Prefetch at 25 MHz | Serial at 33.333 MHz | Prefetch at 33.333 MHz |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 16.408 | 16.506 | 21.877 | 22.007 |
| 2 | 3 | 16.405 | 16.503 | 21.873 | 22.003 |
| 62 | 63 | 15.227 | 15.534 | 20.303 | 20.712 |
| 63 | 64 | 15.225 | 15.531 | 20.299 | 20.708 |
| 254 | 255 | 11.936 | 12.693 | 15.915 | 16.924 |
| 255 | 256 | 11.935 | 12.692 | 15.913 | 16.922 |
| 510 | 511 | 9.266 | 10.205 | 12.355 | 13.607 |
| 511 | 512 | 9.265 | 10.204 | 12.353 | 13.605 |
| **8 decode steps** | | **12.565** | **13.256** | **16.754** | **17.674** |

Cycles per token over the decode steps: 1,989,606.9 serial, 1,885,956.9 with prefetch.

## Memory traffic, instruction counts and vector computation

Serial → prefetch; one number where both are equal.

| Position | DMA read bytes | DMA write bytes | DMA beats | DMA bursts | Retired instructions | Vector dispatches | Vector busy cycles | Expected vector busy | All work counters identical |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 300,770,880 | 10,851,520 | 19,476,400 | 186,083 | 208,026 | 0 | 0 | – | yes |
| 1 | 151,357,824 | 12,359,680 | 10,232,344 | 77,651 | 212,642 | 2,304 | 177,408 | 177,408 | yes |
| 2 | 151,357,824 | 12,359,680 | 10,232,344 | 77,654 | 212,642 | 2,304 | 177,408 | 177,408 | yes |
| 62 | 165,734,784 | 12,359,680 | 11,130,904 | 82,276 | 212,642 | 2,304 | 709,632 | 709,632 | yes |
| 63 | 165,734,784 | 12,359,680 | 11,130,904 | 82,259 | 212,642 | 2,304 | 709,632 | 709,632 | yes |
| 254 | 223,242,624 | 12,359,680 | 14,725,144 | 96,097 | 212,642 | 2,304 | 2,838,528 | 2,838,528 | yes |
| 255 | 223,242,624 | 12,359,680 | 14,725,144 | 96,084 | 212,642 | 2,304 | 2,838,528 | 2,838,528 | yes |
| 510 | 299,919,744 | 12,359,680 | 19,517,464 | 114,536 | 212,642 | 2,304 | 5,677,056 | 5,677,056 | yes |
| 511 | 299,919,744 | 12,359,680 | 19,517,464 | 114,514 | 212,642 | 2,304 | 5,677,056 | 5,677,056 | yes |
| **decode total** | 1,680,509,952 | 98,877,440 | 111,211,712 | 741,071 | 1,701,136 | 18,432 | 18,805,248 | | |

"All work counters identical" covers the whole `dma` record (accepted, read and write bytes, beats and bursts),
the SRAM access counts of the three buffers, retired instructions, busy cycles of the array, vector unit, helper
and SFU, vector dispatches, array steps, and the instruction count of the software run of the same image.
Expected vector busy is head products × 77 cycles × tiles.

Fields of the simulator summary that differ between the schedules, over all positions: `cycles`, `port_a/coaccess_diff_buf`, `port_a/dma_sys_cobusy`, `sync_wait_cycles/systolic`, `vector_dma_overlap_cycles`.

| Position | Waiting for the vector unit | Waiting for DMA | Waiting for SFU | DMA and vector/array busy together (`dma_sys_cobusy`) |
|---:|---:|---:|---:|---:|
| 1 | 11,146,071 → 11,003,991 | 3,073,259 | 7,373,028 | 5,944,432 → 6,071,152 |
| 2 | 11,146,071 → 11,003,991 | 3,073,262 | 7,377,636 | 5,944,432 → 6,071,152 |
| 62 | 11,976,471 → 11,458,071 | 3,578,428 | 7,709,412 | 6,291,952 → 6,791,152 |
| 63 | 11,976,471 → 11,458,071 | 3,578,411 | 7,714,020 | 6,291,952 → 6,791,152 |
| 254 | 15,914,391 → 13,915,671 | 5,655,481 | 8,815,332 | 7,774,192 → 9,753,712 |
| 255 | 15,914,391 → 13,915,671 | 5,655,468 | 8,819,940 | 7,774,192 → 9,753,712 |
| 510 | 21,259,671 → 17,287,191 | 8,424,896 | 10,289,892 | 9,747,952 → 13,701,232 |
| 511 | 21,259,671 → 17,287,191 | 8,424,874 | 10,294,500 | 9,747,952 → 13,701,232 |

The simulator reports SYNC waits on the array and on the vector unit under one name (`systolic`).

### Instruction streams that ran

Read by the verifier's own field extraction from the instruction stream of every image that ran (it uses
neither the compiler nor the driver).

| Position | Words | Key loads / vector products | Serial: product followed directly by the vector wait | Prefetch: next key load issued before the vector wait | Prefetch: in serial place | Key loads / products on the second slot | Moved loads touching the slot in use | Reordered prefetch stream equals serial |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 212,642 | 2,304 / 2,304 | 2,304 | 1,920 | 384 | 1,152 / 1,152 | 0 | yes |
| 2 | 212,642 | 2,304 / 2,304 | 2,304 | 1,920 | 384 | 1,152 / 1,152 | 0 | yes |
| 62 | 212,642 | 2,304 / 2,304 | 2,304 | 1,920 | 384 | 1,152 / 1,152 | 0 | yes |
| 63 | 212,642 | 2,304 / 2,304 | 2,304 | 1,920 | 384 | 1,152 / 1,152 | 0 | yes |
| 254 | 212,642 | 2,304 / 2,304 | 2,304 | 1,920 | 384 | 1,152 / 1,152 | 0 | yes |
| 255 | 212,642 | 2,304 / 2,304 | 2,304 | 1,920 | 384 | 1,152 / 1,152 | 0 | yes |
| 510 | 212,642 | 2,304 / 2,304 | 2,304 | 1,920 | 384 | 1,152 / 1,152 | 0 | yes |
| 511 | 212,642 | 2,304 / 2,304 | 2,304 | 1,920 | 384 | 1,152 / 1,152 | 0 | yes |

In the prefetch stream each moved group is the same four words (opcodes 5,6,7,2: 1,920 times):
two address words, the key LOAD and its DMA wait, standing between the vector MATMUL and the wait for the vector
unit. Putting each group back in front of the next product's CONFIG_TILE and setting the key offsets back to the
serial slot gives the serial stream word for word: the two programs differ in order and key slot only. Slot use
(slot read by the product in flight → slot loaded, in 16-byte units): {"0->2048": 1152, "2048->0": 768}.
Every one of the 16,128 resizable instructions of both streams is at the width the live keys need at every position
(variable attention is active in both schedules).

## Output hashes

| Position | Logits (both schedules) | KV cache (both schedules) | Logits identical | Cache identical | Whole data image identical | Inputs identical |
|---:|---|---|---|---|---|---|
| 0 | `8e79a1a80842085d…` | `512c06af7a518daa…` | yes | yes | yes | yes |
| 1 | `a5d61f064de1ac1a…` | `68f39e4b5ea7f15d…` | yes | yes | yes | yes |
| 2 | `355cc40c48da829d…` | `87a5b6e69b575236…` | yes | yes | yes | yes |
| 62 | `f39221c17f4c6261…` | `7eac22850c17ff6c…` | yes | yes | yes | yes |
| 63 | `c3f5aece9658f13a…` | `8a93f1be5dc97150…` | yes | yes | yes | yes |
| 254 | `229607835e3a84e9…` | `739e452180af7698…` | yes | yes | yes | yes |
| 255 | `a254fc49c367d0f6…` | `fc92a5f169779acc…` | yes | yes | yes | yes |
| 510 | `6cbde294932213a8…` | `276cde65d02fdb07…` | yes | yes | yes | yes |
| 511 | `c964c50ef2b84f94…` | `be2cc422f0fef9e5…` | yes | yes | yes | yes |

Full hashes are in `results/steps.csv`. Compared per position: 804,112 logits words at a decode step and 301,989,888 cache bytes.

## Acceptance checks

| Group | Checks | Failed |
|---|---:|---:|
| Plans: options, compiler events, no fallback, equal apart from the decode program | 23 | 0 |
| Step records: written by the archived driver, halted without fault or violation, no assertion message, finite logits, weights unchanged, tokens, data address | 211 | 0 |
| Cache continuity: software checkpoint, then the schedule's own hardware cache | 18 | 0 |
| Byte-identical logits and complete KV cache between the schedules | 18 | 0 |
| Identical inputs, tokens, weights and software outputs between the schedules | 45 | 0 |
| Unchanged DMA traffic, instruction counts, unit busy cycles and vector computation | 26 | 0 |
| Overlap counter: zero in serial, counted in prefetch | 16 | 0 |
| Instruction streams: widths, moved key loads, second slot, reordered stream equals serial | 81 | 0 |
| Serial control: stated cycle counts and equality with the earlier run | 39 | 0 |
| Stock program on the same simulator | 33 | 0 |
| **Total** | **510** | **0** |

Every check with its result is listed in `results/comparison.json`.

## Stock program control

The stock array program (no vector unit use; the program that made the software history) on the same simulator,
block 0. Positions off the software history (input is a hardware cache that differs from the software one): [1, 2].

| Position | Stock cycles | Logits equal serial / prefetch | Cache equal serial / prefetch | Vector dispatches |
|---:|---:|---|---|---:|
| 0 | 46,191,466 | yes / yes | yes / yes | 0 |
| 1 | 46,481,263 | yes / yes | yes / yes | 0 |
| 2 | 46,485,874 | yes / yes | yes / yes | 0 |

Simulator peak memory of the stock runs: 645 MiB. These three runs are a control of the outputs, not part of the
cycle comparison.

## Plain software differences (original GELU diagnostic)

Each hardware run is also compared by the archived driver with the plain software run of its own image. Between
the two hardware schedules no band applies (they are compared byte for byte, above).
Steps whose hardware data image differs from the plain software image: 18 of 18 (serial and prefetch rows).

| Schedule | Position | Driver's classification | GELU words differing | Max FP16 units | Logit words differing | Cache bytes differing |
|---|---:|---|---:|---:|---:|---:|
| serial | 0 | within the GELU band: logits or cache differ | 6,802 | 3 | 50,257 | 13,186 |
| serial | 1 | within the GELU band: scratch tensors only | 837 | 3 | 0 | 0 |
| serial | 2 | within the GELU band: scratch tensors only | 1,158 | 3 | 0 | 0 |
| serial | 62 | within the GELU band: scratch tensors only | 1,440 | 3 | 0 | 0 |
| serial | 63 | within the GELU band: logits or cache differ | 1,504 | 3 | 730,832 | 33,805 |
| serial | 254 | within the GELU band: scratch tensors only | 1,579 | 3 | 0 | 0 |
| serial | 255 | within the GELU band: logits or cache differ | 1,385 | 3 | 758,364 | 10,316 |
| serial | 510 | within the GELU band: scratch tensors only | 1,586 | 3 | 0 | 0 |
| serial | 511 | within the GELU band: scratch tensors only | 1,700 | 3 | 0 | 0 |
| prefetch | 0 | within the GELU band: logits or cache differ | 6,802 | 3 | 50,257 | 13,186 |
| prefetch | 1 | within the GELU band: scratch tensors only | 837 | 3 | 0 | 0 |
| prefetch | 2 | within the GELU band: scratch tensors only | 1,158 | 3 | 0 | 0 |
| prefetch | 62 | within the GELU band: scratch tensors only | 1,440 | 3 | 0 | 0 |
| prefetch | 63 | within the GELU band: logits or cache differ | 1,504 | 3 | 730,832 | 33,805 |
| prefetch | 254 | within the GELU band: scratch tensors only | 1,579 | 3 | 0 | 0 |
| prefetch | 255 | within the GELU band: logits or cache differ | 1,385 | 3 | 758,364 | 10,316 |
| prefetch | 510 | within the GELU band: scratch tensors only | 1,586 | 3 | 0 | 0 |
| prefetch | 511 | within the GELU band: scratch tensors only | 1,700 | 3 | 0 | 0 |

These are the same differences in both schedules (their data images are identical), inside the documented
GELU band of the hardware unit; the driver's companion run reproduced each hardware image.

## Simulator wall time and memory (host, not chip)

| Schedule | Position | Simulator wall s | Simulator CPU s | Simulator peak memory MiB | Source |
|---|---:|---:|---:|---:|---|
| serial | 0 | 498.9 | 498.4 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| serial | 1 | 214.9 | 214.4 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| serial | 2 | 214.8 | 214.3 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| serial | 62 | 225.8 | 225.4 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| serial | 63 | 230.9 | 230.5 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| serial | 254 | 287.4 | 287.0 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| serial | 255 | 291.3 | 290.9 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| serial | 510 | 376.7 | 376.2 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| serial | 511 | 376.4 | 375.9 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| prefetch | 0 | 404.8 | 404.2 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| prefetch | 1 | 212.0 | 211.5 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| prefetch | 2 | 206.6 | 206.2 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| prefetch | 62 | 235.9 | 235.5 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| prefetch | 63 | 227.9 | 227.5 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| prefetch | 254 | 302.8 | 302.4 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| prefetch | 255 | 346.2 | 345.7 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| prefetch | 510 | 333.7 | 333.3 | 645 | per run: VmHWM of the simulator process, sampled twice a second |
| prefetch | 511 | 329.5 | 329.1 | 645 | per run: VmHWM of the simulator process, sampled twice a second |

Decode steps together: simulator wall 2,218 s serial, 2,195 s prefetch (CPU 2,215 s and 2,191 s).
The PC is shared and its load varied during the runs, so wall times are not a speed comparison of the schedules.

| Job | Exit | Wall s | Peak memory of the job MiB | Disk at end, all experiments, bytes |
|---|---:|---:|---:|---:|
| `01_weights` | 0 | 27.9 | 1,322 | 3,049,766,912 |
| `02_build` | 0 | 62.8 | 619 | 3,239,178,240 |
| `04_replay_earlier` | 0 | 237.1 | 661 | 3,239,337,984 |
| `05_repo_tests` | 0 | 70.9 | 1,129 | 3,438,313,472 |
| `10_model` | 1 | 12.1 | 2,141 | 4,091,105,280 |
| `10b_model_check` | 0 | 0.5 | 3 | 3,811,311,616 |
| `06_selftest_tiny` | 0 | 27.8 | 108 | 3,819,765,760 |
| `11_prepare_plans` | 0 | 48.0 | 3,651 | 3,822,645,248 |
| `20_block1_variable` | 0 | 498.0 | 6,466 | 3,863,384,064 |
| `21_block1_prefetch` | 0 | 506.3 | 6,712 | 3,903,963,136 |
| `22_block3_variable` | 0 | 803.3 | 6,325 | 4,159,115,264 |
| `23_block3_prefetch` | 0 | 712.0 | 6,768 | 4,414,279,680 |
| `24b_early_verify` | 1 | 9.1 | 3,296 | 4,414,439,424 |
| `24_block2_variable` | 0 | 623.0 | 6,035 | 4,556,537,856 |
| `25_block2_prefetch` | 0 | 694.6 | 5,880 | 4,688,166,912 |
| `26_block0_variable` | 0 | 1,004.8 | 6,502 | 4,699,561,984 |
| `27_block0_prefetch` | 0 | 884.0 | 6,853 | 4,710,985,728 |
| `28_block0_array_on` | 0 | 1,264.2 | 6,639 | 4,722,368,512 |
| `29_verify` | 0 | 21.2 | 6,495 | 4,722,593,792 |
| `30_reverify_from_records` | 0 | 18.4 | 6,504 | 3,638,509,568 |

The job's peak memory is the largest resident size of the whole job (driver Python, its software runs and the
simulator); the simulator's own peak is the kernel's high-water mark of the simulator process, sampled from outside.
Largest storage seen by the supervisor, all experiments on this PC counted: 5,386,596,352 of 8,000,000,000 bytes.

## Other checks on the new commit

- The commit's own tests against this simulator (`test_vector_integration`, `test_vector_compiler`, `test_variable_attention`,
  `test_optimization_matrix`, `test_verification_contracts`): pytest's summary line is "174 passed, 1 warning in 17.16s" (no test failed, was skipped or deselected). They include the
  commit's interlock cases: a key LOAD next to the keys in use overlaps the vector product; a LOAD into the keys
  in use, a transposed LOAD and a LOAD into another buffer wait for it.
- Frozen-reference manifest: verified, 74 files.
- Assertion checker scenarios: 388 of 388 as expected; canary: stopped the run on the self-test assertion.
- Wrapper and verifier self-test on the driver's small synthetic model, same simulator: 275 checks, 0 failed
  (decode cycles 748,497 serial, 728,481 prefetch, overlap 16,320). Three negative controls on copies of
  its records were each rejected for the stated reason: one changed logits bit and one changed cache bit (both
  found and named), serial records presented as the prefetch schedule, and one changed DMA counter.
- The verification was repeated after the cleanup from the kept records alone (no worktree, model or simulator):
  its `comparison.json` and `steps.csv` are byte-identical to the ones reported here (`host/reverify.txt`).

## Run notes

- `10_model` shows exit 1 in the job table: its comparison with the kept model record stopped on the folder the
  checkpoint lay in (bytes and SHA-256 were equal). The model it had written was not made again; `10b_model_check`
  repeated the comparison without that path and passed.
- `24b_early_verify` shows exit 1 by design: it ran after the 64-key and 512-key blocks, when the three checks that
  need all nine positions could not pass yet; every other check passed (`results/early_blocks_1_3/`).
- The first listing of the simulator's Verilator arguments missed the first argument (`-GGEMV_ENABLE`); it was
  written again from the same build, without a rebuild. Both listings are in `setup/`.

## Missing or not verified

- **No quality result.** Nothing here measures perplexity or token agreement of the trained model; equal outputs
  between two schedules do not establish a trained batch-16 quality pass.
- **No timing or physical result.** The overlap path was not synthesized or timed here; tokens/s assume the clock.
- **One memory model.** Every run used one 16-byte beat per cycle (`--fast-beats --beat-interval 1`). The saving
  depends on how long a key load takes against a vector product; other memory speeds were not run.
- **Serial fallback not exercised on this model.** Every packed group had room for the second key slot, so the
  compiler's fallback to the serial order was not taken here; it is covered only by the commit's own unit test.
- **One configuration.** Batch 16, 512-key capacity, `weight_only_int8_quarot`; no other batch, preset or model.
- **No assertion was made to fire in the simulator that ran the model.** The canary that proves the assertion
  channel is live is compiled only into the checker's own bench (same Verilator, same assertion file); the
  commit keeps it out of the program runner. For the runner the evidence is the `--assert` build, the assertion
  messages found in its binary (the five new ones among them), the enable flop that rises after reset in the
  source, and that no run printed an assertion message or ended with a non-zero status.
- **Overlap observed through counters and assertions.** No waveform of the overlapping cycles was inspected.
- **Nine positions, one prompt set.** Positions 0, 1, 2, 62, 63, 254, 255, 510, 511 of the archived streams; the
  eight-step total is a sum over these eight decode positions, not a whole-sequence average.
- **Software history reused, not regenerated.** The batch-16 software history and its cache checkpoints were copied
  from the variable-attention validation; the stock plan compiled in this tree has the same three program digests
  as the program that made it, and the model digests are equal.
- **Weights downloaded again.** The public GPT-2 124M weights file was fetched once more from the model hub (pinned
  revision, size and SHA-256 checked) because the checkpoint of the earlier runs had been deleted; nothing was uploaded.
- **Stored outputs stay on the PC.** Logits rows, caches and instruction streams are in the results folder, not in
  the compact package; the package holds their hashes and the comparison.

## Resources

- os: Ubuntu 24.04.5 LTS, kernel 7.0.0, x86_64
- cpu: 12th Gen Intel(R) Core(TM) i9-12900K; logical CPUs 24; memory 126 GiB
- python: Python 3.12.3
- numpy 2.5.4
- torch 2.15.0+cu132
- pytest 9.2.0
- safetensors 0.8.0
- verilator: Verilator 5.037 devel rev v5.036-106-ge84fe3651
- main checkout: branch main, HEAD fbe1be8a1d9c6f5fb874302a08d40b8cb0c41cc6, 0 changed files, 1 worktree (the scratch worktree was removed with git worktree remove, then git worktree prune)
- origin/main, fetched only and not merged: 8ef7c15b56101f9c243d65c3123f749dc42b63b2
- nothing committed or pushed by this run: local main is where it was before the fetch
- scratch folder of this experiment: emptied (0 files left)
- results folder without the ZIP: 1111146496 bytes allocated (du -s -B1); of that work 1110114304
- with the 2527207424 bytes of the earlier experiments: 3638353920 of 8000000000
- earlier variable-attention results: unchanged (381 files); its ZIP sha256 cdf1ee6d9db03f66b7890f5551e988b913283ac2a85699106fb62b37e536a999 as before
- earlier packages, SHA256SUMS verified: 20261230:ok 20261231_sim124m:ok 20261231_section5:ok

## In this package

- `REPORT.md`, `COMMANDS.md`, `SHA256SUMS`
- `results/steps.csv` (one row per step and schedule), `results/comparison.json` (every check, every compared value),
  `results/driver_summary/` (the archived driver's own summary), `results/early_blocks_1_3/` (after the first two blocks)
- `records/`: plans, site tables, step records, raw simulator summaries, per-step observations, model and software
  history records, the replay of the earlier image
- `wrapper/kp.py`, `wrapper/kp_verify.py`, `scripts/`, `setup/`, `host/`, `selftest/`, `resources/`
- Left out: weights, checkpoints, program images, data dumps, stored logits and caches, instruction streams,
  token ids (replaced by count and digest), and every machine path (replaced by placeholders).
