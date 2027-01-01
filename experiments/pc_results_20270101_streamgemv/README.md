# Streaming GEMV on trained GPT-2 124M at batch 1: results package (compact copy)

## About this copy

This folder is a compact copy of a local results package made on the Linux PC on 2027-01-01. The run itself
committed and pushed nothing and changed no tracked file of the repository; this copy was added to the
repository afterwards, on request. `REPORT.md` is the package's own report, unchanged. Where it says that
everything is local, that nothing was committed and that `main` stayed at `2036245`, it describes the run.

- **What was run:** the array baseline, `CompilerOptions(qkt_vector=True, variable_attention=True,
  key_prefetch=True, stream_gemv=False)`, against the streaming schedule, the same options with
  `stream_gemv=True`, on the trained GPT-2 124M checkpoint (all 12 layers, full vocabulary,
  `weight_only_int8_quarot`, batch 1, 512-token capacity, the first archived input stream), through an external
  wrapper around the archived driver `experiments/pc_results_20261230/section4/driver/s4.py`. One simulator,
  built with assertions, 1 GiB of simulated DRAM, `GEMV_ENABLE=1` and `STREAM_GEMV_ENABLE=1`, ran every step of
  both schedules and of the stock program (no vector, no streaming) that serves as a control.
- **Tree that was tested:** commit `203624555681af3b836f47e746e970bc85166847` (git tree
  `df55aa0bd2d057694cfb15443c21063736ee8481`), in a detached worktree. No patch was applied.
- **Positions:** 0, 1, 2, 62, 63, 254, 255, 510, 511 with `--fast-beats --beat-interval 1` (position 0 is the
  prefill); positions 62, 63, 510, 511 again with `--beat-interval 4`. Consecutive steps continue from each
  schedule's own hardware cache; each block starts from a software checkpoint.
- **Not a quality result:** equal outputs of the two schedules do not show trained-model quality.
- **Not a timing result:** the cycles are simulated with an ideal memory model; the tokens per second assume
  the clock. 33.333 MHz is taken as 33,333,000 Hz.
- **In this copy (212 files, about 1.8 MB):** this README; `REPORT.md` and `COMMANDS.md`; the per-step table and
  the machine-readable comparison (`results/`, with the archived driver's own summary and the early result
  after two of the four blocks); the wrapper and the independent verifier (`wrapper/`; `wrapper_versions/` has
  the two versions of the wrapper the supervisor recorded, and every job that ran the wrapper ran the final
  one); the stage scripts (`scripts/`); the setup records (`setup/`); tool versions, revisions, the repeat of
  the verification and the final state (`host/`); the self-test of wrapper and verifier with its five negative
  controls, as first run and as repeated with the final verifier (`selftest/`); plans, step records, per-step
  observations and the raw simulator summaries of both memory settings, the replay of the earlier image, the
  records of the kept paired replay, the software history record and the model setup records (`records/`);
  the supervisor's job records, the disk ledger and the simulator memory samples (`resources/`).
- **Left in the local package** (391 files, about 3.9 MB; its ZIP is 912,178 bytes, SHA-256
  `111898d105cbf8358fc14f614cdda199bed06e58f05779feed45630f7b66cfa2`): the attempt records other than the raw
  simulator summaries, among them the byte-level difference listings against the plain software run
  (`records/interval1/attempts/`, `records/interval4/attempts/`), the two tables of attention instruction
  sites (`records/plan/sites_b1_*.json`), the job logs (`resources/logs/`) and `SHA256SUMS`. `REPORT.md` and
  `COMMANDS.md` name those files by their path in the package; such paths do not resolve here.
- **On the PC only:** the kept paired replay (both program images of position 511, their complete data dumps
  and the simulator binary, about 1.5 GB) and the stored logits and caches of every step.
  `records/kept_replay/` holds its commands, layouts, simulator summaries and the replay record.
- **Never in the package:** weights, program images, data dumps, stored logits and caches, instruction streams,
  token ids. Lists of token ids in the records are replaced by their count and, for longer lists, a digest;
  the simulator's own copy of a logits row by its count and a digest.
- **Changed for this copy:** `scripts/env.sh` takes the machine paths from the environment (`TACCEL_REPO`,
  `TACCEL_SCRATCH`, `TACCEL_PKG`, `TACCEL_ARCHIVE`, `TACCEL_VARATTN`, `TACCEL_EARLIER`, `TACCEL_PYTHON`,
  `TACCEL_OSS_CAD_SUITE`) where the package shows placeholders. `TACCEL_PKG` must be a writable copy of this
  folder outside the repository, because job records and logs are written into it. Every other file is as in
  the package, where local paths and names already read `<repo>`, `<tree>`, `<scratch>`, `<results>`,
  `<varattn-results>`, `<prefetch-results>`, `<pc-results-20261230>` and `<python>`.

## Results in brief

Chip cycles are counters of the simulated design. They do not depend on the host.

`--fast-beats --beat-interval 1`:

| Position | Live keys | Baseline cycles | Streaming cycles | Fewer cycles | Baseline / streaming | Array busy, baseline | Array busy, streaming | Streaming busy |
|---|---|---|---|---|---|---|---|---|
| 0 (prefill) | – | 15,076,513 | 15,076,513 | 0 % | 1.0000 | 9,961,814 | 9,961,814 | 0 |
| 1 | 2 | 15,048,791 | 11,208,644 | 25.52 % | 1.3426 | 9,935,750 | 74,880 | 7,818,881 |
| 2 | 3 | 15,049,079 | 11,208,932 | 25.52 % | 1.3426 | 9,935,750 | 74,880 | 7,818,881 |
| 62 | 63 | 15,188,903 | 11,348,756 | 25.28 % | 1.3384 | 9,965,126 | 104,256 | 7,818,881 |
| 63 | 64 | 15,189,192 | 11,349,045 | 25.28 % | 1.3384 | 9,965,126 | 104,256 | 7,818,881 |
| 254 | 255 | 15,734,088 | 11,893,941 | 24.41 % | 1.3229 | 10,082,630 | 221,760 | 7,818,881 |
| 255 | 256 | 15,734,375 | 11,894,228 | 24.41 % | 1.3229 | 10,082,630 | 221,760 | 7,818,881 |
| 510 | 511 | 16,461,000 | 12,620,853 | 23.33 % | 1.3043 | 10,239,302 | 378,432 | 7,818,881 |
| 511 | 512 | 16,461,287 | 12,621,140 | 23.33 % | 1.3043 | 10,239,302 | 378,432 | 7,818,881 |
| **8 decode steps** | | **124,866,715** | **94,145,539** | **24.60 %** | **1.3263** | **80,445,616** | **1,558,656** | **62,551,048** |

`--fast-beats --beat-interval 4`:

| Position | Live keys | Baseline cycles | Streaming cycles | Fewer cycles | Baseline / streaming | Streaming busy |
|---|---|---|---|---|---|---|
| 62 | 63 | 51,878,519 | 49,957,887 | 3.70 % | 1.0384 | 38,708,617 |
| 63 | 64 | 51,878,808 | 49,958,176 | 3.70 % | 1.0384 | 38,708,617 |
| 510 | 511 | 55,247,256 | 53,326,624 | 3.48 % | 1.0360 | 38,708,617 |
| 511 | 512 | 55,247,543 | 53,326,911 | 3.48 % | 1.0360 | 38,708,617 |

- Logits and the complete KV cache are byte-identical between the two schedules at all nine positions and at the
  four repeated with `--beat-interval 4`; so is the whole data image. 1,179 checks ran and none failed.
- Streaming saves 3,840,147 cycles at every decode position with one cycle per read beat: 15,608,339 against
  11,768,192 cycles per token over the eight decode steps (24.60 % fewer, 1.3263×). The prefill program is the same
  in both schedules.
- With `--beat-interval 4` it saves 1,920,632 cycles per token, 1.0360× to 1.0384×: still faster, by 3.5 % to 3.7 %.
  Only these two memory settings were measured; nothing is claimed for a slower memory.
- `--beat-interval N` paces this memory model at N + 1 core cycles per read beat for N > 1, although its comment
  says N: the streaming unit was busy 5.0131 cycles per beat with N = 4 against 1.0126 with N = 1
  (`rtl/verilator/include/testbench.h`). Both schedules ran on the same model.
- Projected over the eight decode steps: 1.602 against 2.124 tokens per second at 25 MHz, 2.136 against
  2.832 at 33.333 MHz.
- DMA traffic is identical in both schedules at every position (1,254,176,256 bytes read and 46,851,584
  written over the eight decode steps, in the same beats and bursts). WBUF writes fall from 64,272,896 to
  2,501,120, one fewer per streaming beat; WBUF reads fall by the same number.
- Each decode step makes 1,335 `MATMUL.S` dispatches in 7,721,472 beats, which is every linear weight of the
  model (123,543,552 bytes); none in the prefill or in the baseline. Streaming busy cycles are counted apart
  from the array: the simulator's one "systolic" figure covers the array, the vector unit and the streaming
  unit, and array busy here is that figure less vector busy less streaming busy.
- The array is busy 64.43 % of all decode cycles in the baseline and 1.66 % with streaming. What stays on
  it is the 144 attention-times-value products of a decode step.
- Attention is unchanged: 144 vector dispatches per decode step and the same vector busy cycles in both
  schedules. `key_prefetch=True` forms no group at batch 1 in either schedule, and the vector/DMA overlap counter
  is zero.
- Software equivalence, checked separately from the schedule comparison: of 35 hardware steps none is byte-identical
  to the plain software run of the same image; 32 differ in scratch only and 3 in logits or cache (position 254
  in the baseline, the streaming schedule and the stock program, identically). Every difference is reproduced
  bit for bit by the GELU-rounding companion run. The largest GELU difference is 3 FP16 units against a band of
  3: the band is fully used.
- No cycle regression was found. The stock program takes the cycles recorded in
  `experiments/pc_results_20261230/` at all nine positions on the new simulator, with the same logits and cache,
  and the program image kept by the variable-attention validation replays with the same cycles and dump.
- No run printed an assertion or error message. No assertion was made to fire in the simulator that ran the
  model; the assertion self-test of the commit, with its canary, ran in the repository's own bench.
- The eight-step figures are sums over these eight positions, not an average over a whole sequence.
- The full tables, the acceptance checks, the host cost and the open items are in `REPORT.md`.
