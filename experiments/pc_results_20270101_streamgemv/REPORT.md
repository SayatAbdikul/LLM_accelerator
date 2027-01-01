# Streaming GEMV on trained GPT-2 124M at batch 1: array baseline against `MATMUL.S`

Validation of commit `203624555681af3b836f47e746e970bc85166847` on the Linux PC, 2027-01-01.
Everything is local: no patch was needed or applied, and nothing was committed or pushed. Chip cycles below are
counters of the simulated design and do not depend on the host. Simulator wall time and memory are this shared
PC's and are reported separately; they say nothing about the chip.

## Answers

- **The two hardware schedules matched.** At all 9 positions with one core cycle per read beat (the prefill and
  8 decode steps) and at the 4 positions repeated with `--beat-interval 4`, the streaming schedule's logits row and
  complete KV cache are byte-for-byte the baseline's: 653,341 logits words and 245,366,784 cache bytes
  compared, no difference. The whole data image (scratch included) is identical at 13 of 13 comparisons.
- **Cycles per token, one cycle per read beat:** 15,608,339 baseline and 11,768,192 streaming, averaged
  over the 8 decode steps: 24.60 % fewer, speedup 1.3263×. By context length the speedup runs
  from 1.3043× (512 keys) to 1.3426× (2 keys); the cycles saved per token are the same at every decode position: 3,840,147.
- **Projected tokens/s over those steps:** 1.602 → 2.124 at 25 MHz; 2.136 → 2.832 at 33.333 MHz.
- **`--beat-interval 4`:** position 63: 51,878,808 → 49,958,176 cycles (1.0384×); position 511: 55,247,543 → 53,326,911 cycles (1.0360×).
  Still faster, but the gain shrinks with slow memory: 1,920,632 cycles saved per token against 3,840,147 at one cycle per beat,
  3.48 % to 3.70 % fewer cycles instead of 23.33 % to 25.28 %.
- **DMA traffic is unchanged:** 1,254,176,256 bytes read and 46,851,584 written over the 8 decode steps in both
  schedules, in the same number of beats. **WBUF writes fall** from 64,272,896 to 2,501,120 (96.11 % fewer), exactly one per
  streaming beat; WBUF reads fall from 64,272,896 to 2,501,120 (96.11 % fewer).
- **Streaming:** 1,335 `MATMUL.S` dispatches and 7,721,472 beats per token (123,543,552 weight bytes: every
  linear weight of the model), 7,818,881 streaming busy cycles per token on average, 1.0126 per beat.
- **Array:** busy 10,055,702 cycles per token in the baseline and 194,832 with streaming (64.43 % and 1.66 % of all cycles).
  Streaming time is counted apart: the simulator's one "systolic" busy figure covers the array, the vector unit and the
  streaming unit, and array busy here is that figure less vector busy less streaming busy.
- **Attention is unchanged:** 144 vector dispatches per token in both schedules, the same vector busy cycles, and the
  144 attention-times-value products stay on the array. `key_prefetch=True` does nothing at batch 1: the compiler
  reports 0 packed groups in either schedule, and the vector/DMA overlap counter is 0 and 0.
- **Regressions:** no cycle regression found: the streaming schedule is faster at every decode position at both memory speeds, though its gain falls to 3.5–3.7 % with `--beat-interval 4`.
  The stock program takes the archived number of cycles at 9 of 9 positions on the new simulator (identical program at 9).
  The program image kept by the variable-attention validation replays in 26,273,095 cycles (earlier 26,273,095), same dump.
- **Software equivalence (separate from the schedule comparison):** of 35 hardware steps, 0 equal the software
  model's run of the same image byte for byte, 32 differ in scratch only, and 3 differ in logits or cache;
  every difference is reproduced bit for bit by the GELU-rounding companion run (yes). The largest GELU difference is 3 FP16 units,
  which is the whole band of 3: there is no margin left. Logits or cache differ at position 254 only, the same in
  `b1_array@on`, `b1_baseline`, `b1_stream`; the first package's batch-1 run differed there too.
- **Host cost (this PC, not the chip):** simulator peak memory 364 MiB; largest whole job, with the driver's
  Python, 4,252 MiB. Largest disk use sampled 7,014,789,120 bytes of the 8,000,000,000 allowed, earlier
  experiments included. Wall time of all jobs 2.34 h.
- **Checks:** 1179 run, 0 failed.
- This is an equivalence and cost result on simulated cycles at batch 1. It is **not** a quality result for the
  trained model and not a timing result: the tokens/s figures assume the clock, they do not show the design meets it.

## What was compared

- Source: one detached worktree at the commit under test (0 changed or untracked files).
  Tree `df55aa0bd2d057694cfb15443c21063736ee8481`.
- Simulator, one binary for every step of both schedules, both memory speeds and the stock program: SHA-256
  `c0b47c2b944c71ea9f2727e97a4122b12bd7b49803ac4b4637315d9ac74786b1`, parameters {"DRAM_SIZE": "1073741824", "FETCH_BUFFER_ENABLE": "1'b1", "GEMV_ENABLE": "1'b1", "HELPER_SYNTH_MODE": "1", "SFU_SYNTH_MODE": "1", "STREAM_GEMV_ENABLE": "1'b1", "SYSTOLIC_ARCH_MODE": "1"},
  built fresh from that commit (`run_program_synth`, one build worker).
  - verilator arguments: -GGEMV_ENABLE=1'b1 -GSTREAM_GEMV_ENABLE=1'b1 --timing --x-assign --x-initial -DSFU_SYNTH_NO_DPI -GSYSTOLIC_ARCH_MODE=1 -GSFU_SYNTH_MODE=1 -GHELPER_SYNTH_MODE=1 -GFETCH_BUFFER_ENABLE=1'b1 -GDRAM_SIZE=1073741824 --top-module --assert -CFLAGS -O2 
  - assertion file compiled in: 2 reference(s) in the build's file list
  - assertion properties in that file: 66
  - assertion-failure messages in the runner binary (strings | grep -c 'Assertion failed'): 62
  - named assertions of this commit's streaming unit and of the vector unit found in the binary's messages (occurrences):
  - 3 a_gemv_exclusive
  - 3 a_gemv_launch
  - 3 a_key_prefetch
  - 3 a_key_prefetch_write
  - 3 a_stream_data
  - 3 a_stream_launch
  - 3 a_stream_owner
  - 3 a_vector_key_read
  - the key-prefetch validation's runner held 59 such messages; the three added here are the streaming assertions
- Assertions: `--assert` with `assertions/taccel_sva.sv` bound to the top module. No run printed an assertion or
  error message and every run ended with exit status 0 (checked per step). No assertion was made to fire in the
  simulator that ran the model; the checker's own bench, built with the same Verilator, passed its scenarios and
  its canary.
- Model: trained GPT-2 124M, checkpoint SHA-256 `e30b0d787e3fa85669b8594801f61a03291455cade9899aa89131c24e6fc5fb8`, all 12 layers, full
  vocabulary, preset `weight_only_int8_quarot`, batch 1, 512-token capacity, the first stream of the archived
  `section4/streams.json`. Rotated and calibrated payload `5905935c146cd773a937cc5016a86d5348992c550de5a359986a31eef63d94e7`,
  scales `6cbefff561b16db9c1628f72c27adda3e72d2ae2f2b5373dbbf02454d67b8f4a`: made by the archived driver's own setup in this tree and equal to the record kept
  by the key-prefetch validation.
- Baseline: `CompilerOptions(qkt_vector=True, variable_attention=True, key_prefetch=True, stream_gemv=False)`.
  Candidate: `CompilerOptions(qkt_vector=True, variable_attention=True, key_prefetch=True, stream_gemv=True)`.
  Options differing between the two compiles: stream_gemv.
- Compiler's account of the candidate: 1,335 streaming products in the decode program, none in prefill,
  123,543,552 weight bytes = 7,721,472 beats, which is every linear weight of the model
  (123,543,552 bytes: 12 × 768² in each of the 12 layers and the 768 × 50,272 padded head). By layer kind:
  - `blockN_fcN`: 528 products, 56,623,104 bytes
  - `blockN_headN_key`: 144 products, 7,077,888 bytes
  - `blockN_headN_query`: 144 products, 7,077,888 bytes
  - `blockN_headN_value`: 144 products, 7,077,888 bytes
  - `blockN_out_proj`: 60 products, 7,077,888 bytes
  - `lm_head`: 315 products, 38,608,896 bytes
  Shapes K×N: 256x256 (144), 256x512 (144), 768x128 (12), 768x160 (590), 768x32 (13), 768x64 (432). No layer fell back to the array.
- Decode program: baseline 92,334 words with 1,479 array products and 144 vector products; candidate
  90,518 words with 1,335 `MATMUL.S`, 144 array and 144 vector products. The compiler's own DMA load total is
  162,388,032 bytes for both.
- Identical in both plans: weights (yes), prefill program (yes), sizes, scales and layout
  (differences: 0). Data address of every run: 1,488,672, the largest default of the three
  plans compiled here (baseline 1,484,256, streaming 1,469,728, stock 1,488,672) and the address of the
  first package's batch-1 runs.
- Identical inputs: the same software checkpoints (cache before positions 62, 254 and 510, and the empty cache at
  position 0) start each block in both schedules; inside a block each schedule continues from its own hardware
  cache, and those caches are byte-identical between the schedules.
- Software history: generated here with the stock program of this tree (batch 1, 512 positions), because the first
  package kept only the record of its batch-1 history. The new record equals the archived one at all 9 targets and 3
  checkpoints (yes); the stock program is the archive's (yes).

## Cycles per token and speedup by context length

One core cycle per 16-byte read beat (`--fast-beats --beat-interval 1`). Batch 1: one token per step.

| Position | Context (keys) | Baseline cycles | Streaming cycles | Saved | Reduction | Speedup | tokens/s at 25 MHz, baseline → streaming | tokens/s at 33.333 MHz, baseline → streaming |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (prefill) | 1 | 15,076,513 | 15,076,513 | 0 | – | – | 1.658 → 1.658 | 2.211 → 2.211 |
| 1 | 2 | 15,048,791 | 11,208,644 | 3,840,147 | 25.52 % | 1.3426× | 1.661 → 2.230 | 2.215 → 2.974 |
| 2 | 3 | 15,049,079 | 11,208,932 | 3,840,147 | 25.52 % | 1.3426× | 1.661 → 2.230 | 2.215 → 2.974 |
| 62 | 63 | 15,188,903 | 11,348,756 | 3,840,147 | 25.28 % | 1.3384× | 1.646 → 2.203 | 2.195 → 2.937 |
| 63 | 64 | 15,189,192 | 11,349,045 | 3,840,147 | 25.28 % | 1.3384× | 1.646 → 2.203 | 2.195 → 2.937 |
| 254 | 255 | 15,734,088 | 11,893,941 | 3,840,147 | 24.41 % | 1.3229× | 1.589 → 2.102 | 2.119 → 2.803 |
| 255 | 256 | 15,734,375 | 11,894,228 | 3,840,147 | 24.41 % | 1.3229× | 1.589 → 2.102 | 2.118 → 2.802 |
| 510 | 511 | 16,461,000 | 12,620,853 | 3,840,147 | 23.33 % | 1.3043× | 1.519 → 1.981 | 2.025 → 2.641 |
| 511 | 512 | 16,461,287 | 12,621,140 | 3,840,147 | 23.33 % | 1.3043× | 1.519 → 1.981 | 2.025 → 2.641 |
| **8 decode steps** | | **124,866,715** | **94,145,539** | **30,721,176** | **24.60 %** | **1.3263×** | **1.602 → 2.124** | **2.136 → 2.832** |

The prefill step runs the same program in both schedules (streaming is emitted for single-token decode only), so
its cycles are equal. Tokens/s = clock / cycles of the step; 33.333 MHz is taken literally as 33,333,000 Hz.

### Slow memory: `--beat-interval 4`

Positions 62 and 63, and 510 and 511, run again with `--fast-beats --beat-interval 4`, each block from the same
software checkpoint and continuing from its own hardware cache.

| Position | Context (keys) | Baseline cycles | Streaming cycles | Saved | Reduction | Speedup | tokens/s at 25 MHz, baseline → streaming | tokens/s at 33.333 MHz, baseline → streaming | Cycles against `--beat-interval 1`, baseline / streaming |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 62 | 63 | 51,878,519 | 49,957,887 | 1,920,632 | 3.70 % | 1.0384× | 0.482 → 0.500 | 0.643 → 0.667 | 3.416× / 4.402× |
| 63 | 64 | 51,878,808 | 49,958,176 | 1,920,632 | 3.70 % | 1.0384× | 0.482 → 0.500 | 0.643 → 0.667 | 3.416× / 4.402× |
| 510 | 511 | 55,247,256 | 53,326,624 | 1,920,632 | 3.48 % | 1.0360× | 0.453 → 0.469 | 0.603 → 0.625 | 3.356× / 4.225× |
| 511 | 512 | 55,247,543 | 53,326,911 | 1,920,632 | 3.48 % | 1.0360× | 0.453 → 0.469 | 0.603 → 0.625 | 3.356× / 4.225× |

Against the one-cycle runs of the same schedule and position: same program, logits, cache and whole data image in all 8 cases (yes);
same DMA bytes and beats (yes), same SRAM accesses (yes), same streaming dispatches and beats. Only cycle counts change with the memory speed.

Where the cycles go when the memory is slow (the two figures in a cell are `--beat-interval 1` → `4`):

| Position | Schedule | Cycles | Added cycles per read beat | Cycles waiting for DMA | Cycles waiting for the array or streaming slot | Cycles with DMA and the array/vector/streaming side busy together | Streaming busy cycles per beat |
|---:|---|---:|---:|---:|---:|---:|---:|
| 62 | baseline | 15,188,903 → 51,878,519 | 3.812 | 3,196,722 → 15,876,110 | 9,932,151 → 9,634,287 | 5,961,512 → 7,880,167 | – |
| 62 | streaming | 11,348,756 → 49,957,887 | 4.011 | 1,568,925 → 7,762,161 | 7,895,945 → 38,520,761 | 7,756,228 → 38,645,964 | 1.0126 → 5.0131 |
| 63 | baseline | 15,189,192 → 51,878,808 | 3.812 | 3,196,723 → 15,876,111 | 9,932,151 → 9,634,287 | 5,961,512 → 7,880,167 | – |
| 63 | streaming | 11,349,045 → 49,958,176 | 4.011 | 1,568,926 → 7,762,162 | 7,895,945 → 38,520,761 | 7,756,228 → 38,645,964 | 1.0126 → 5.0131 |
| 510 | baseline | 16,461,000 → 55,247,256 | 3.822 | 3,722,899 → 18,498,927 | 10,516,791 → 10,218,927 | 5,961,512 → 7,880,167 | – |
| 510 | streaming | 12,620,853 → 53,326,624 | 4.011 | 2,091,070 → 10,364,818 | 8,480,585 → 39,105,401 | 7,756,228 → 38,645,964 | 1.0126 → 5.0131 |
| 511 | baseline | 16,461,287 → 55,247,543 | 3.822 | 3,722,898 → 18,498,926 | 10,516,791 → 10,218,927 | 5,961,512 → 7,880,167 | – |
| 511 | streaming | 12,621,140 → 53,326,911 | 4.011 | 2,091,069 → 10,364,817 | 8,480,585 → 39,105,401 | 7,756,228 → 38,645,964 | 1.0126 → 5.0131 |

Both schedules read the same 10,149,252 beats at position 511. The slow memory adds 3.82 cycles per read beat to the
baseline and 4.01 to the streaming schedule, so the cycles saved per token fall from 3,840,147 to 1,920,632. These are
measurements; why the baseline loses a little less per beat was not examined further.

What the setting means: the simulator's memory model describes `--beat-interval N` as N cycles per read beat in
steady state. Measured on the streaming path, a beat took 5.0131 busy cycles with N = 4 against 1.0126 with N = 1:
four more, not three. As the model is written (`rtl/verilator/include/testbench.h`), an accepted beat is followed by
N − 1 idle cycles, then one cycle in which the next beat is presented, and it is accepted in the cycle after: five
cycles per beat for N = 4. Both schedules ran on the same model, so the comparison is like for like, but the
setting is nearer five core cycles per beat than four. The tables name the flag's value.

Scope: only `--beat-interval` 1 and 4 were measured. The saving halved between them; nothing is claimed for a
slower memory. The model calls N > 1 a fixed-rate memory, so the two tokens/s columns of the table above, which
apply the same cycles per beat at 25 and at 33.333 MHz, describe two different memories.

## DMA traffic

| Position | Read bytes (both) | Write bytes (both) | Read beats (both) | Read bursts, baseline | Read bursts, streaming | Write bursts (both) | Bytes per cycle, baseline | Bytes per cycle, streaming |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 153,066,048 | 5,561,536 | 9,566,628 | 48,299 | 48,299 | 12,479 | 10.522 | 10.522 |
| 1 | 153,102,912 | 5,856,448 | 9,568,932 | 48,225 | 48,225 | 12,695 | 10.563 | 14.182 |
| 2 | 153,102,912 | 5,856,448 | 9,568,932 | 48,225 | 48,225 | 12,695 | 10.563 | 14.181 |
| 62 | 154,001,472 | 5,856,448 | 9,625,092 | 48,513 | 48,513 | 12,695 | 10.525 | 14.086 |
| 63 | 154,001,472 | 5,856,448 | 9,625,092 | 48,514 | 48,514 | 12,695 | 10.524 | 14.086 |
| 254 | 157,595,712 | 5,856,448 | 9,849,732 | 49,378 | 49,378 | 12,695 | 10.388 | 13.742 |
| 255 | 157,595,712 | 5,856,448 | 9,849,732 | 49,377 | 49,377 | 12,695 | 10.388 | 13.742 |
| 510 | 162,388,032 | 5,856,448 | 10,149,252 | 50,530 | 50,530 | 12,695 | 10.221 | 13.331 |
| 511 | 162,388,032 | 5,856,448 | 10,149,252 | 50,529 | 50,529 | 12,695 | 10.221 | 13.330 |

Streaming keeps the DRAM weight traffic: bytes and beats are equal at every position. DMA counters that differ at
decode positions: none. A value a / b in a "both" column would mean the schedules differ there.

## WBUF, ABUF and ACCUM accesses

| Position | WBUF writes, baseline | WBUF writes, streaming | Fewer (= streaming beats) | WBUF reads, baseline | WBUF reads, streaming | Fewer | ABUF reads / writes, baseline | ABUF reads / writes, streaming | ACCUM reads / writes, baseline | ACCUM reads / writes, streaming |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 7,804,792 | 7,804,792 | 0 | 7,804,792 | 7,804,792 | 0 | 8,328,556 / 1,918,648 | 8,328,556 / 1,918,648 | 63,151 / 984,448 | 63,151 / 984,448 |
| 1 | 7,804,792 | 83,320 | 7,721,472 | 7,804,792 | 83,320 | 7,721,472 | 8,282,188 / 1,874,584 | 615,580 / 1,874,584 | 63,151 / 975,808 | 63,151 / 96,088 |
| 2 | 7,804,792 | 83,320 | 7,721,472 | 7,804,792 | 83,320 | 7,721,472 | 8,282,188 / 1,874,584 | 615,580 / 1,874,584 | 63,151 / 975,808 | 63,151 / 96,088 |
| 62 | 7,860,952 | 139,480 | 7,721,472 | 7,860,952 | 139,480 | 7,721,472 | 8,338,348 / 1,875,880 | 671,740 / 1,875,880 | 64,879 / 977,536 | 64,879 / 97,816 |
| 63 | 7,860,952 | 139,480 | 7,721,472 | 7,860,952 | 139,480 | 7,721,472 | 8,338,348 / 1,875,880 | 671,740 / 1,875,880 | 64,879 / 977,536 | 64,879 / 97,816 |
| 254 | 8,085,592 | 364,120 | 7,721,472 | 8,085,592 | 364,120 | 7,721,472 | 8,562,988 / 1,881,064 | 896,380 / 1,881,064 | 71,791 / 984,448 | 71,791 / 104,728 |
| 255 | 8,085,592 | 364,120 | 7,721,472 | 8,085,592 | 364,120 | 7,721,472 | 8,562,988 / 1,881,064 | 896,380 / 1,881,064 | 71,791 / 984,448 | 71,791 / 104,728 |
| 510 | 8,385,112 | 663,640 | 7,721,472 | 8,385,112 | 663,640 | 7,721,472 | 8,862,508 / 1,887,976 | 1,195,900 / 1,887,976 | 81,007 / 993,664 | 81,007 / 113,944 |
| 511 | 8,385,112 | 663,640 | 7,721,472 | 8,385,112 | 663,640 | 7,721,472 | 8,862,508 / 1,887,976 | 1,195,900 / 1,887,976 | 81,007 / 993,664 | 81,007 / 113,944 |

The weight tiles no longer pass through WBUF in the streaming schedule; what remains there is what the program
still loads or copies into WBUF (the checks require the weight-tile loads to fall by exactly the streaming beats and
every other WBUF write to be unchanged). ABUF reads and ACCUM writes fall as well: see the table.

## Streaming GEMV: dispatches, beats and busy cycles

| `--beat-interval` | Position | Dispatches | Beats | Streaming busy cycles | Busy cycles per beat | Share of the step's cycles |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 (prefill) | 0 | 0 | 0 | – | – |
| 1 | 1 | 1,335 | 7,721,472 | 7,818,881 | 1.0126 | 69.76 % |
| 1 | 2 | 1,335 | 7,721,472 | 7,818,881 | 1.0126 | 69.76 % |
| 1 | 62 | 1,335 | 7,721,472 | 7,818,881 | 1.0126 | 68.90 % |
| 1 | 63 | 1,335 | 7,721,472 | 7,818,881 | 1.0126 | 68.89 % |
| 1 | 254 | 1,335 | 7,721,472 | 7,818,881 | 1.0126 | 65.74 % |
| 1 | 255 | 1,335 | 7,721,472 | 7,818,881 | 1.0126 | 65.74 % |
| 1 | 510 | 1,335 | 7,721,472 | 7,818,881 | 1.0126 | 61.95 % |
| 1 | 511 | 1,335 | 7,721,472 | 7,818,881 | 1.0126 | 61.95 % |
| 4 | 62 | 1,335 | 7,721,472 | 38,708,617 | 5.0131 | 77.48 % |
| 4 | 63 | 1,335 | 7,721,472 | 38,708,617 | 5.0131 | 77.48 % |
| 4 | 510 | 1,335 | 7,721,472 | 38,708,617 | 5.0131 | 72.59 % |
| 4 | 511 | 1,335 | 7,721,472 | 38,708,617 | 5.0131 | 72.59 % |

One beat is one accepted 128-bit read, 16 weight bytes. Streaming busy cycles are the simulator's
`stream_gemv_cycles`: they include the DMA stalls and the result writes of each product, so they overlap DMA busy
time by design and are not added to it. The baseline has no streaming field in any summary (the simulator
leaves the three fields out when there was no dispatch).

## Busy cycles, with streaming apart from the array

| Position | Schedule | Cycles | "Systolic" busy (simulator) | Array busy | Streaming busy | Vector busy | SFU busy | Helper busy | Array utilization | Array steps |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | baseline | 15,076,513 | 9,961,814 | 9,961,814 | 0 | 0 | 436,303 | 122,880 | 66.08 % | 8,201,364 |
| 0 | streaming | 15,076,513 | 9,961,814 | 9,961,814 | 0 | 0 | 436,303 | 122,880 | 66.08 % | 8,201,364 |
| 1 | baseline | 15,048,791 | 9,946,838 | 9,935,750 | 0 | 11,088 | 470,575 | 39,936 | 66.02 % | 8,187,828 |
| 1 | streaming | 11,208,644 | 7,904,849 | 74,880 | 7,818,881 | 11,088 | 470,575 | 39,936 | 0.67 % | 26,496 |
| 2 | baseline | 15,049,079 | 9,946,838 | 9,935,750 | 0 | 11,088 | 470,863 | 39,936 | 66.02 % | 8,187,828 |
| 2 | streaming | 11,208,932 | 7,904,849 | 74,880 | 7,818,881 | 11,088 | 470,863 | 39,936 | 0.67 % | 26,496 |
| 62 | baseline | 15,188,903 | 10,009,478 | 9,965,126 | 0 | 44,352 | 491,599 | 39,936 | 65.61 % | 8,215,476 |
| 62 | streaming | 11,348,756 | 7,967,489 | 104,256 | 7,818,881 | 44,352 | 491,599 | 39,936 | 0.92 % | 54,144 |
| 63 | baseline | 15,189,192 | 10,009,478 | 9,965,126 | 0 | 44,352 | 491,887 | 39,936 | 65.61 % | 8,215,476 |
| 63 | streaming | 11,349,045 | 7,967,489 | 104,256 | 7,818,881 | 44,352 | 491,887 | 39,936 | 0.92 % | 54,144 |
| 254 | baseline | 15,734,088 | 10,260,038 | 10,082,630 | 0 | 177,408 | 560,719 | 39,936 | 64.08 % | 8,326,068 |
| 254 | streaming | 11,893,941 | 8,218,049 | 221,760 | 7,818,881 | 177,408 | 560,719 | 39,936 | 1.86 % | 164,736 |
| 255 | baseline | 15,734,375 | 10,260,038 | 10,082,630 | 0 | 177,408 | 561,007 | 39,936 | 64.08 % | 8,326,068 |
| 255 | streaming | 11,894,228 | 8,218,049 | 221,760 | 7,818,881 | 177,408 | 561,007 | 39,936 | 1.86 % | 164,736 |
| 510 | baseline | 16,461,000 | 10,594,118 | 10,239,302 | 0 | 354,816 | 652,879 | 39,936 | 62.20 % | 8,473,524 |
| 510 | streaming | 12,620,853 | 8,552,129 | 378,432 | 7,818,881 | 354,816 | 652,879 | 39,936 | 3.00 % | 312,192 |
| 511 | baseline | 16,461,287 | 10,594,118 | 10,239,302 | 0 | 354,816 | 653,167 | 39,936 | 62.20 % | 8,473,524 |
| 511 | streaming | 12,621,140 | 8,552,129 | 378,432 | 7,818,881 | 354,816 | 653,167 | 39,936 | 3.00 % | 312,192 |

Array busy = "systolic" busy − vector busy − streaming busy. Array utilization = array busy / cycles of the step.
The archived driver's own records put streaming time into its array figure (it predates the streaming unit); the
figures here are taken from the raw simulator summaries.

With `--beat-interval 4`:

| Position | Schedule | Cycles | Array busy | Streaming busy | Vector busy | Array utilization |
|---:|---|---:|---:|---:|---:|---:|
| 62 | baseline | 51,878,519 | 9,965,126 | 0 | 44,352 | 19.21 % |
| 62 | streaming | 49,957,887 | 104,256 | 38,708,617 | 44,352 | 0.21 % |
| 63 | baseline | 51,878,808 | 9,965,126 | 0 | 44,352 | 19.21 % |
| 63 | streaming | 49,958,176 | 104,256 | 38,708,617 | 44,352 | 0.21 % |
| 510 | baseline | 55,247,256 | 10,239,302 | 0 | 354,816 | 18.53 % |
| 510 | streaming | 53,326,624 | 378,432 | 38,708,617 | 354,816 | 0.71 % |
| 511 | baseline | 55,247,543 | 10,239,302 | 0 | 354,816 | 18.53 % |
| 511 | streaming | 53,326,911 | 378,432 | 38,708,617 | 354,816 | 0.71 % |

Waiting, one cycle per read beat (cycles the program stood at a SYNC, by what it waited for):

| Position | DMA wait, baseline | DMA wait, streaming | Array-slot wait, baseline | Array-slot wait, streaming | SFU wait, baseline | SFU wait, streaming | Retired instructions, baseline | Retired instructions, streaming |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,164,540 | 3,164,540 | 9,884,487 | 9,884,487 | 423,657 | 423,657 | 93,198 | 93,198 |
| 1 | 3,164,898 | 1,537,533 | 9,869,511 | 7,833,305 | 458,793 | 458,339 | 92,334 | 90,518 |
| 2 | 3,164,898 | 1,537,533 | 9,869,511 | 7,833,305 | 459,081 | 458,627 | 92,334 | 90,518 |
| 62 | 3,196,722 | 1,568,925 | 9,932,151 | 7,895,945 | 479,817 | 479,363 | 92,334 | 90,518 |
| 63 | 3,196,723 | 1,568,926 | 9,932,151 | 7,895,945 | 480,105 | 479,651 | 92,334 | 90,518 |
| 254 | 3,422,227 | 1,792,702 | 10,182,711 | 8,146,505 | 548,937 | 548,483 | 92,334 | 90,518 |
| 255 | 3,422,226 | 1,792,701 | 10,182,711 | 8,146,505 | 549,225 | 548,771 | 92,334 | 90,518 |
| 510 | 3,722,899 | 2,091,070 | 10,516,791 | 8,480,585 | 641,097 | 640,643 | 92,334 | 90,518 |
| 511 | 3,722,898 | 2,091,069 | 10,516,791 | 8,480,585 | 641,385 | 640,931 | 92,334 | 90,518 |

The array-slot wait of the streaming schedule includes the waits for its `MATMUL.S` products: the program waits for
them on the same SYNC slot as for array products.

## Attention execution

| Position | Live keys | 16-key tiles | Vector dispatches (both) | Vector busy cycles, baseline | Vector busy cycles, streaming | Vector/DMA overlap, baseline / streaming | Attention sites at the live width | Array products left in the streaming program |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 1 | 144 | 11,088 | 11,088 | 0 / 0 | 864 of 864 | 144 (all attention × value: yes) |
| 2 | 3 | 1 | 144 | 11,088 | 11,088 | 0 / 0 | 864 of 864 | 144 (all attention × value: yes) |
| 62 | 63 | 4 | 144 | 44,352 | 44,352 | 0 / 0 | 864 of 864 | 144 (all attention × value: yes) |
| 63 | 64 | 4 | 144 | 44,352 | 44,352 | 0 / 0 | 864 of 864 | 144 (all attention × value: yes) |
| 254 | 255 | 16 | 144 | 177,408 | 177,408 | 0 / 0 | 864 of 864 | 144 (all attention × value: yes) |
| 255 | 256 | 16 | 144 | 177,408 | 177,408 | 0 / 0 | 864 of 864 | 144 (all attention × value: yes) |
| 510 | 511 | 32 | 144 | 354,816 | 354,816 | 0 / 0 | 864 of 864 | 144 (all attention × value: yes) |
| 511 | 512 | 32 | 144 | 354,816 | 354,816 | 0 / 0 | 864 of 864 | 144 (all attention × value: yes) |

Every query-key product of both schedules runs on the vector unit (144 per decode step), sized to the live
keys; the vector unit's dispatches and busy cycles are identical in the two schedules at every position. The
144 products left on the array in the streaming program are the attention-weights × values product of each head,
whose second operand is cached data, not a weight tile.
Key prefetch: requested in both schedules, but at batch 1 the compiler forms 0 packed groups, so no key load is
moved and the overlap counter stays 0. This is reported as found, not counted as a failure.

## Correctness

### Hardware against hardware

| `--beat-interval` | Position | Logits identical | Complete KV cache identical | Whole data image identical | Same input cache | Logits words compared | Cache bytes compared |
|---:|---:|---|---|---|---|---:|---:|
| 1 | 0 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 1 | 1 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 1 | 2 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 1 | 62 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 1 | 63 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 1 | 254 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 1 | 255 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 1 | 510 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 1 | 511 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 4 | 62 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 4 | 63 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 4 | 510 | yes | yes | yes | yes | 50,257 | 18,874,368 |
| 4 | 511 | yes | yes | yes | yes | 50,257 | 18,874,368 |

The comparison is on stored bytes with no tolerance. The logits row is the full vocabulary as FP16 words; the
cache is the complete 512-token KV cache of all 12 layers.

### Software equivalence, checked separately

Every hardware step is compared by the archived driver with the software model's run of exactly the same program
image. Where the hardware image differs, the driver's companion run substitutes the hardware's GELU outputs into
the software model and must then reproduce the hardware image bit for bit, with every GELU output inside the
repository's band. No band applies between the two hardware schedules.

- 35 hardware steps: 0 byte-identical to plain software, 32 with scratch differences only,
  3 with logits or cache differences.
- The software run of each schedule on the software history equals that history: yes.

| `--beat-interval` | Schedule | Position | GELU words differing | Largest GELU difference (FP16 units) | Band | Logits words differing | Largest logits difference (FP16 units) | Top-1 changed | Cache bytes differing | Companion reproduces hardware |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `b1_baseline` | 0 | 440 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_baseline` | 1 | 42 | 2 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_baseline` | 2 | 123 | 2 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_baseline` | 62 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_baseline` | 63 | 120 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_baseline` | 254 | 134 | 3 | 3 | 50,257 | 22 | 0 | 5,788 | yes |
| 1 | `b1_baseline` | 255 | 146 | 2 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_baseline` | 510 | 166 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_baseline` | 511 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_stream` | 0 | 440 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_stream` | 1 | 42 | 2 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_stream` | 2 | 123 | 2 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_stream` | 62 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_stream` | 63 | 120 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_stream` | 254 | 134 | 3 | 3 | 50,257 | 22 | 0 | 5,788 | yes |
| 1 | `b1_stream` | 255 | 146 | 2 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_stream` | 510 | 166 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_stream` | 511 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_array@on` | 0 | 440 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_array@on` | 1 | 42 | 2 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_array@on` | 2 | 123 | 2 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_array@on` | 62 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_array@on` | 63 | 120 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_array@on` | 254 | 134 | 3 | 3 | 50,257 | 22 | 0 | 5,788 | yes |
| 1 | `b1_array@on` | 255 | 146 | 2 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_array@on` | 510 | 166 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 1 | `b1_array@on` | 511 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 4 | `b1_baseline` | 62 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 4 | `b1_baseline` | 63 | 120 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 4 | `b1_baseline` | 510 | 166 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 4 | `b1_baseline` | 511 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 4 | `b1_stream` | 62 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 4 | `b1_stream` | 63 | 120 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 4 | `b1_stream` | 510 | 166 | 3 | 3 | 0 | 0 | 0 | 0 | yes |
| 4 | `b1_stream` | 511 | 111 | 3 | 3 | 0 | 0 | 0 | 0 | yes |

Position 254: the GELU differences reach the outputs there. 50,257 logits words differ from plain software by at most
22 FP16 units, the top-1 token is unchanged (0 rows changed), and 5,788 cache bytes differ. The difference is
the same in the baseline, the streaming schedule and the stock program, and the companion run reproduces the hardware
image bit for bit. Because each schedule continues from its own hardware cache, position 255 starts from a cache
that is off the software history; the input cache is still identical between the schedules there (checked).
The largest GELU difference anywhere is 3 FP16 units against a band of 3: the band is fully used.

### Controls

- **Stock program on the same simulator** (9 positions): its logits and cache equal both schedules' at 9 of 9 positions;
  no vector or streaming dispatch in any stock run. Positions whose input cache is off the software history: [255].
- **Stock program against the first package's batch-1 runs** (another simulator build, without the vector unit): identical
  program at 9 of 9 positions; identical cycles at positions [0, 1, 2, 62, 63, 254, 255, 510, 511]; identical logits and cache at [0, 1, 2, 62, 63, 254, 255, 510, 511].

  | Position | Stock cycles here | Stock cycles in the first package | Baseline cycles | Streaming cycles |
  |---:|---:|---:|---:|---:|
  | 0 | 15,076,513 | 15,076,513 | 15,076,513 | 15,076,513 |
  | 1 | 17,714,099 | 17,714,099 | 15,048,791 | 11,208,644 |
  | 2 | 17,714,387 | 17,714,387 | 15,049,079 | 11,208,932 |
  | 62 | 17,731,667 | 17,731,667 | 15,188,903 | 11,348,756 |
  | 63 | 17,731,956 | 17,731,956 | 15,189,192 | 11,349,045 |
  | 254 | 17,786,964 | 17,786,964 | 15,734,088 | 11,893,941 |
  | 255 | 17,787,251 | 17,787,251 | 15,734,375 | 11,894,228 |
  | 510 | 17,860,692 | 17,860,692 | 16,461,000 | 12,620,853 |
  | 511 | 17,860,979 | 17,860,979 | 16,461,287 | 12,621,140 |

- **Earlier image on the new simulator:** the program image kept by the variable-attention validation (batch 16, position 63)
  run directly, outside driver and wrapper: 26,273,095 cycles (earlier 26,273,095), dump identical (yes),
  0 of 24 summary fields differing, no simulator output.
- **Kept paired replay:** both kept images of position 511 were run again from the kept folder on the kept simulator:
  - `b1_baseline_p511_interval1`: 16,461,287 cycles (kept run 16,461,287), 0 of 24 summary fields differing, dump identical: yes
  - `b1_stream_p511_interval1`: 12,621,140 cycles (kept run 12,621,140), 0 of 27 summary fields differing, dump identical: yes
  Between the two kept dumps: logits identical (yes, 100,514 bytes), cache identical (yes, 18,874,368 bytes), whole dump identical: yes.
- **The commit's own tests, on the simulators built here** (the 1 GiB one, and a second 16 MiB build with the streaming
  unit left at its default, off, for the repository's disabled-unit test):
  - `Verified 74 frozen source/fixture files`
  - `manifest exit 0`
  - `46 passed in 68.60s (0:01:08)`
  - `pytest (streaming) exit 0`
  - `175 passed, 1 warning in 17.06s`
  - `pytest (vector, compiler, contracts) exit 0`
  - `48 / 48 tests passed`
  - `decode bench exit 0`
  - `388 / 388 scenario runs as expected`
  - `PASS: canary stopped on a_selftest_canary (exit status 134)`
  - `sva scenarios exit 0`
- **Tooling self-test** on the driver's small synthetic model (window 64, batch 1), end to end through the same wrapper,
  simulator and verifier as the model runs: 619 checks, 0 failed; decode cycles 167,916 → 108,088.
  Five altered copies of its records were each rejected for the stated reason: one changed logits bit and one
  changed cache bit; the baseline's records presented as the streaming schedule; one changed streaming counter;
  one-cycle records presented as the four-cycle repetition; the baseline's runs presented under the streaming plan.
  The self-test was made twice: before the model runs with the verifier as it then was (613 checks, 0 failed), and
  again after them (jobs `60_selftest_tiny_final`, `61_selftest_verify_final`) because one check had been added to the
  verifier in between (that the only array products left in the streaming program are the attention-times-value
  products). The figures above are the second run's; the cycle counts of the two runs are the same.

### Checks: 1179 run, 0 failed

No check failed.

## Host cost: memory, disk and wall time

| Job | Exit | Wall time (s) | Peak memory of the whole job (MiB) | Simulator peak in the job (MiB) | Disk in use after (bytes, earlier experiments included) |
|---|---:|---:|---:|---:|---:|
| `01_weights` | 0 | 27 | 1,403 | – | 4,164,530,176 |
| `02_build` | 0 | 65 | 579 | – | 4,354,334,720 |
| `03_build_off` | 0 | 66 | 600 | – | 4,543,873,024 |
| `04_repo_tests` | 0 | 144 | 1,129 | 22 | 4,856,025,088 |
| `05_selftest_tiny` | 1 | 13 | 102 | 8 | 4,857,589,760 |
| `05b_selftest_verify` | 1 | 1 | 3 | – | 4,858,798,080 |
| `05c_selftest_verify` | 1 | 1 | 4 | – | 4,863,602,688 |
| `05d_selftest_verify` | 1 | 1 | 39 | – | 4,864,974,848 |
| `05e_selftest_verify` | 0 | 1 | 40 | – | 4,864,987,136 |
| `06_replay_earlier` | 0 | 227 | 661 | 645 | 4,865,196,032 |
| `10_model` | 0 | 14 | 2,142 | – | 5,011,132,416 |
| `11_prepare_plans` | 0 | 15 | 3,099 | – | 5,011,341,312 |
| `12_reference_b1` | 0 | 661 | 4,185 | – | 5,026,004,992 |
| `20_block1_baseline` | 0 | 277 | 4,178 | 364 | 5,029,072,896 |
| `21_block1_stream` | 0 | 190 | 4,161 | 364 | 5,031,911,424 |
| `22_block3_baseline` | 0 | 297 | 3,825 | 364 | 5,794,910,208 |
| `23_block3_stream` | 0 | 210 | 4,223 | 364 | 6,557,908,992 |
| `24_block2_baseline` | 0 | 282 | 3,803 | 364 | 6,567,514,112 |
| `24a_early_verify` | 1 | 1 | 199 | – | 6,558,072,832 |
| `25_block2_stream` | 0 | 198 | 3,558 | 364 | 6,576,922,624 |
| `26_block0_baseline` | 0 | 402 | 4,178 | 364 | 6,578,089,984 |
| `27_block0_stream` | 0 | 322 | 4,205 | 364 | 6,579,269,632 |
| `28_block1_baseline_interval4` | 0 | 821 | 4,232 | 364 | 6,582,165,504 |
| `29_block1_stream_interval4` | 0 | 774 | 3,897 | 364 | 6,584,999,936 |
| `30_block3_baseline_interval4` | 0 | 883 | 3,556 | 364 | 6,602,264,576 |
| `31_block3_stream_interval4` | 0 | 832 | 4,186 | 364 | 6,619,537,408 |
| `32_block0_array_on` | 0 | 461 | 4,039 | 364 | 6,620,704,768 |
| `33_block1_array_on` | 0 | 324 | 3,800 | 364 | 6,623,518,720 |
| `34_block2_array_on` | 0 | 322 | 4,252 | 364 | 6,632,914,944 |
| `35_block3_array_on` | 0 | 322 | 3,896 | 364 | 6,650,171,392 |
| `39_verify` | 0 | 2 | 686 | – | 6,650,564,608 |
| `50_replay_kept` | 0 | 240 | 381 | 364 | 6,653,374,464 |
| `60_selftest_tiny_final` | 0 | 16 | 102 | 8 | 6,654,754,816 |
| `61_selftest_verify_final` | 0 | 1 | 41 | – | 6,662,275,072 |
| `62_reverify_from_records` | 0 | 2 | 585 | – | 5,283,491,840 |

- Jobs that ended with a non-zero exit: `05_selftest_tiny`, `05b_selftest_verify`, `05c_selftest_verify`, `05d_selftest_verify`. They are the verification step of the tooling
  self-test, stopped by mistakes in the verifier and in its control script (not in the design or in a run); each was
  corrected and the step repeated under a new job name, and the last one passed.
- `24a_early_verify` ended with exit 1 by design: it verified the first two blocks while the others had not run yet, and its
  only failed checks are the two that require all nine positions.
- All jobs together: 8,414 s (2.34 h) of wall time, one heavy job at a time, each pinned to one
  performance core of a shared machine.
- Simulator wall time for the 8 decode steps at one cycle per beat: 1,052 s baseline, 725 s streaming
  (CPU time 1,049 s and 723 s).
- Simulator peak resident memory: 381,222,912 to 381,370,368 bytes (364 MiB) over 35 runs, 35 of them measured per
  run as the kernel's VmHWM of the simulator process, sampled from outside. The simulated DRAM is 1 GiB, but only
  touched pages are resident.
- Largest whole job (driver's Python with the model, its software run and the simulator): 4,252 MiB.
- Disk: largest use sampled during any job 7,014,789,120 bytes, counted as this run's scratch and results folders plus
  the 3,639,996,416 bytes earlier experiments of this project had left; limit 8,000,000,000.
  The sampler can miss a short peak, so the bound is stated too: the largest use before any simulator job, 6,653,321,216
  bytes, plus the 762,477,104 bytes one step needs for its program image and data dump (the driver's own figure) gives
  7,415,798,320 bytes as the upper estimate (one step's files at a time, as the driver runs). The weights were downloaded into the scratch folder, not into a cache elsewhere.
  - main checkout: branch main, HEAD 203624555681af3b836f47e746e970bc85166847, 0 changed files, 1 worktree (the scratch worktree was removed with git worktree remove, then git worktree prune)
  - origin/main: 203624555681af3b836f47e746e970bc85166847 (local main was fast-forwarded to it before the run; nothing was committed or pushed by this run)
  - ignored files in the checkout: 6078464 bytes (6078464 before this run)
  - scratch folder of this experiment: emptied (0 files left)
  - results folder without the ZIP: 1643184128 bytes allocated (du -s -B1); of that the kept paired replay 1494245376, the record folders 106807296 and 40239104
  - with the 3639996416 bytes of the earlier experiments: 5283180544 of 8000000000 (the package ZIP is written after this record and adds its own size; 911415 bytes of ZIP present now)
  - earlier variable-attention results: unchanged (382 files, its ZIP among them)
  - earlier key-prefetch results: unchanged (339 files, its ZIP among them)
  - earlier packages, SHA256SUMS verified: 20261230:ok 20261231_sim124m:ok 20261231_section5:ok
- Headroom: this run's sampled peak was 3,374,792,704 bytes above the 3,639,996,416 it started from. Another run of this
  size fits under the 8,000,000,000-byte limit only while what is kept from this one and from the earlier runs leaves
  that much free; see the final state above.

## What this does not show

- Not a quality result: the comparison is between two hardware schedules and against the software model on one
  input stream at batch 1. Token-level quality of the trained model is not measured here.
- Not a timing result: cycles are counted in simulation with an ideal memory of one 16-byte beat per core cycle
  (or the slower `--beat-interval 4` model). The clock frequencies are assumptions for the projection.
- Batch 1 only. The compiler emits streaming for single-stream decode; the prefill program is identical in both
  schedules (checked) and batch 16 was neither compiled nor run here.

## Files

- `results/steps.csv`: one row per step, schedule and memory speed. `results/comparison.json`: every check and comparison.
- `records/`: plans, step records, raw simulator summaries and observations of both memory speeds; the software
  history record; the model record; the replay records. No weights, program images, dumps, logits or token ids.
- `wrapper/sg.py`, `wrapper/sg_verify.py`, `scripts/`: how it was run. `COMMANDS.md`: the commands in order.
- On the PC only: the kept paired replay (both program images of position 511 with commands, layouts, summaries,
  complete data dumps and the simulator binary) and the stored logits and caches of every step.
