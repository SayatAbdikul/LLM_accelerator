# Key prefetch with vector/DMA overlap on trained GPT-2 124M: results package (compact copy)

## About this copy

This folder is a compact copy of a local results package made on the Linux PC on 2027-01-01. The run itself
committed and pushed nothing and changed no tracked file of the repository; this copy was added to the
repository afterwards, on the same day, on request. `REPORT.md` is the package's own report, unchanged. Where it
says that nothing was committed and that `main` stayed at `fbe1be8`, it describes the run.

- **What was run:** the serial vector schedule, `CompilerOptions(qkt_vector=True, variable_attention=True,
  key_prefetch=False)`, against the prefetch one, `CompilerOptions(qkt_vector=True, variable_attention=True,
  key_prefetch=True)`, on the trained GPT-2 124M checkpoint (`weight_only_int8_quarot`, batch 16, 512-key
  capacity), through an external wrapper around the archived driver
  `experiments/pc_results_20261230/section4/driver/s4.py`, with one 1 GiB vector simulator, built with
  assertions, for every step.
- **Tree that was tested:** commit `8ef7c15b56101f9c243d65c3123f749dc42b63b2` (git tree
  `b481665ee6e81716666f74e42a7890f56cbcad3d`), in a detached worktree. No patch was applied.
- **Not a quality result:** equal outputs of the two schedules do not show trained batch-16 quality.
- **Not a timing result:** the cycles are simulated at one 16-byte memory beat per cycle; the tokens per second
  assume the clock. 33.333 MHz is taken as 33,333,000 Hz.
- **In this copy (142 files, about 1.3 MB):** this README; `REPORT.md` and `COMMANDS.md`; the per-step table and
  the machine-readable comparison (`results/`, with the archived driver's own summary and the early result
  after the 64-key and 512-key blocks); the wrapper and the independent verifier (`wrapper/`); the stage scripts
  (`scripts/`); the setup records (`setup/`); tool versions, revisions, the repeat of the verification and the
  final state (`host/`); the self-test of wrapper and verifier with its three negative controls (`selftest/`);
  plans, step records, per-step observations, the raw simulator summaries, the replay of the earlier image, the
  software history record and the model setup records (`records/`); the supervisor's job records, the disk
  ledger and the simulator memory samples (`resources/`).
- **Left in the local package** (250 files, about 16.5 MB; its ZIP is 1,635,087 bytes, SHA-256
  `77522276a6a1d3a2ef60273e750bd201aabc52ee12c4fa10567f83312386d0b5`): the attempt records other than the raw
  simulator summaries, among them the byte-level difference listings against the plain software run
  (`records/attempts/`), the two tables of the 16,128 resizable instructions
  (`records/plan/sites_b16_*.json`), the job logs (`resources/logs/`) and `SHA256SUMS`. `REPORT.md` and
  `COMMANDS.md` name those files by their path in the package; such paths do not resolve here.
- **Never in the package:** weights, program images, data dumps, stored logits and caches, instruction streams,
  token ids. Lists of token ids in the records are replaced by their count and, for longer lists, a digest;
  the simulator's own copy of a logits row by its count and a digest.
- **Changed for this copy:** `scripts/env.sh` takes the machine paths from the environment (`TACCEL_REPO`,
  `TACCEL_SCRATCH`, `TACCEL_PKG`, `TACCEL_ARCHIVE`, `TACCEL_EARLIER`, `TACCEL_PYTHON`,
  `TACCEL_OSS_CAD_SUITE`) where the package shows placeholders. `TACCEL_PKG` must be a writable copy of this
  folder outside the repository, because job records and logs are written into it. Every other file is as in
  the package, where local paths and names already read `<repo>`, `<tree>`, `<scratch>`, `<session-scratch>`,
  `<results>`, `<varattn-results>`, `<pc-results-20261230>`, `<python>` and `<oss-cad-suite>`.

## Results in brief

Chip cycles are counters of the simulated design. They do not depend on the host.

| Position | Live keys | Serial cycles | Prefetch cycles | Fewer cycles | Serial / prefetch | Overlap cycles |
|---|---|---|---|---|---|---|
| 0 (prefill) | – | 46,191,466 | 46,191,466 | 0 % | 1.0000 | 0 |
| 1 | 2 | 24,378,055 | 24,234,055 | 0.591 % | 1.0059 | 126,720 |
| 2 | 3 | 24,382,666 | 24,238,666 | 0.591 % | 1.0059 | 126,720 |
| 62 | 63 | 26,268,504 | 25,750,104 | 1.973 % | 1.0201 | 499,200 |
| 63 | 64 | 26,273,095 | 25,754,695 | 1.973 % | 1.0201 | 499,200 |
| 254 | 255 | 33,511,125 | 31,512,405 | 5.964 % | 1.0634 | 1,979,520 |
| 255 | 256 | 33,515,720 | 31,517,000 | 5.964 % | 1.0634 | 1,979,520 |
| 510 | 511 | 43,167,964 | 39,195,484 | 9.202 % | 1.1014 | 3,953,280 |
| 511 | 512 | 43,172,550 | 39,200,070 | 9.201 % | 1.1013 | 3,953,280 |
| **8 decode steps** | | **254,669,679** | **241,402,479** | **5.210 %** | **1.0550** | **13,117,440** |

- Logits and the complete KV cache are byte-identical between the two schedules at all nine positions.
- The serial schedule reproduces the variable schedule of `experiments/pc_results_20261231_varattn/` at every
  position: same program, logits, cache, data image and simulator counters.
- DMA traffic, retired instructions, vector dispatches and vector busy cycles are identical in both schedules at
  every position; `vector_dma_overlap_cycles` is zero in every serial run.
- The prefetch program moves 1,920 of the 2,304 key loads of a decode step under the previous head's vector
  product (384 packed groups; the first load of a group stays in its serial place).
- Projected over the eight decode steps: 12.565 against 13.256 tokens per second at 25 MHz, 16.754 against 17.674
  at 33.333 MHz.
- The eight-step figures are sums over these eight positions, not an average over a whole sequence.
- 510 checks ran and none failed. The full tables, the acceptance checks and the open items are in `REPORT.md`.
