# TACCEL experiments on the Linux PC: results package (compact copy)

## About this copy

This folder is a compact copy of a local results package. The run itself committed, pushed, uploaded and sent
nothing, and changed no tracked file of the repository; this copy was added to the repository afterwards, on
2026-12-31, on request. Everything after this section is the package's own README, and "this folder" there
means the local package.

- **In this copy (78 files, about 0.6 MB):** this README; the write-ups `section1/RESULTS.md`,
  `section2/RESULTS.md`, `section3/RESULTS.md`, `section4/RESULTS.md` and `section5/assessment.txt`; the
  section 4 summary tables and CSV (`section4/summary/`); the job table and disk ledger (`JOBS.md`,
  `ledger.csv`); host and tool versions (`host/`); the scripts (`scripts/`); the new driver sources
  (`section1/driver/`, `section1/idcheck/`, `section2/driver/`, `section4/driver/`); the section 4 input token
  streams (`section4/streams.json`) and the pilot patch as it applied (`section4/pilot/applied.diff`).
- **Left in the local package** (which has 2,462 files and about 42 MB in all, counting the 78 here): the
  per-job records and logs (`runs/`, `logs/`, `pool/`), the raw counter JSON and step records, test logs,
  quality reports, self-test and logits-capture evidence, `SHA256SUMS`, `scratch_removed_manifest.tsv.gz` and
  `task_prompt.txt`. The text below and the write-ups name those files by their path in the package; such paths
  do not resolve here. `scripts/07_preserve_extras.sh` copies `task_prompt.txt` from scratch in its last step;
  that file is not published, so the step fails there unless a task text is supplied.
- **Source of the token streams:** `section4/streams.json` holds the first 8,192 token IDs of the tracked
  `software/tests/fixtures/generated/wikitext2_stage5_eval.txt` (its SHA-256 is the `eval_text_sha256` field).
- **Changed for this copy:** local absolute paths are replaced in seven files. `scripts/env.sh` and
  `scripts/watch.sh` take them from the environment (`TACCEL_REPO`, `TACCEL_SCRATCH`, `TACCEL_PKG`,
  `TACCEL_PYTHON`; `TACCEL_PKG` must be a writable copy of this folder outside the repository, because job
  records and logs are written into it). `host/revisions.txt`, `host/tools.txt`, `host/optional_tools.txt`,
  `section5/assessment.txt` and `section4/pilot/applied.diff` show `<REPO>`, `<SCRATCH>`, `<VENV>` and
  `<OSS_CAD_SUITE>`. This README has "(compact copy)" in its title, and this section and the heading "Run and
  package" in place of the package's opening sentence ("Local only. Nothing here was committed, pushed, uploaded
  or sent anywhere, and no tracked file of the repository was changed."). Every other file is byte-identical to
  the package's, whose `SHA256SUMS` file has SHA-256
  `f8f0d57bd662675934af2000c6ef233596a849c09be2622605749e19cc5f1b5b`.

## Run and package

- Main revision `71e8bf0732335ce825c149748fe2af4c5ba78b12` (worktree `current`); correctness control
  `66c599e4c689d90e04de6a370e88ff7a36bf7c58` (worktree `stock`). Both were clean detached worktrees in scratch.
- Host: i9-12900K (8 performance cores, 8 efficiency cores), 126 GiB RAM, Ubuntu 24.04, shared with other
  users' jobs for the whole run. Details: `host/`.
- Tools: Verilator 5.037 (the Mac used 5.044), GNU Make 4.3, g++ 13.3.0, Python 3.12.3, NumPy 2.5.4 (Mac: 2.2.6),
  torch 2.15.0 (conversion metadata records 2.11.0). Nothing was installed system-wide.
- Per-section results: `section1/RESULTS.md`, `section2/RESULTS.md`, `section3/RESULTS.md`,
  `section4/RESULTS.md`, `section5/assessment.txt`.
- Every job: `JOBS.md` (table), `runs/NAME.json` (exit code, wall time, peak memory of the process group, disk),
  `logs/NAME.log`, `ledger.csv`. Queue definitions and final states: `pool/`.
- Integrity: `SHA256SUMS` (all files of this folder). `scratch_removed_manifest.tsv.gz` lists the SHA-256 and size
  of every scratch file removed at the end (6,560 files, 1,442,698,817 bytes).

## Kinds of result

- **Measured:** the software quality metric of section 2; wall time, peak memory and disk of every job.
- **Simulated:** every hardware result (RTL simulation in Verilator): the co-simulations of sections 1 and 2, the
  32 comparisons of section 3, and all cycle counts and counters of section 4.
- **Estimated:** tokens per second and step times in section 4, which multiply simulated cycles by an assumed
  clock of 30 ns or 40 ns. No clock, area, power or energy figure was measured.
- **Blocked:** section 5 (tools and PDK absent); the checkpoint conversion as written (finding 1; the pinned
  file was rebuilt and verified another way).
- **Unsupported by the code as it is** (not run; details and the missing capability of each in
  `section4/RESULTS.md`): value prefetch with any pilot head map or with active rows; skipped single-head
  clears with packed heads; head maps and active rows at batch 1 (the only single-stream row marker is specific
  to the two-layer model). A combined vector-and-active schedule does not exist at batch 16: vector scores
  replace exactly the products that the row marks act on.

## Status by section

| Section | Kind of result | Status |
|---|---|---|
| 1. GPT-2 124M co-simulation, both revisions | simulated (RTL simulation compared with the golden model) | **Complete.** One executed pass per revision, identical measurements. Checkpoint conversion as written fails on Linux (finding 1). |
| 2. Quality gate and RTL replay | measured (software quality metric); simulated (RTL replay) | **Complete.** Software gate passed (+4.05 % perplexity, limit 5 %); three RTL steps exact on logits and cache. |
| 3. 32 synthetic comparisons | simulated | **Complete.** 32 of 32 jobs; counts 32 / 126 / 48 / 30 / 120 as required. |
| 4. Trained-model performance (GPT-2 124M) | simulated; tokens per second estimated from assumed clocks | **Complete.** 108 of 108 hardware steps accepted (12 schedules at 9 positions; 36 of them the four primary batch-16 schedules). All schedules agree bit for bit with each other; 4 of 18 batch-and-position cases differ from the plain golden model (finding 4). |
| 5. Physical checks | blocked | **Blocked as written**: no sv2v, OpenSTA, OpenROAD or ABC binary on this PC and no PDK cache; nothing installed or pulled. |

## Findings

1. **The checkpoint pin cannot be reproduced by the converter on Linux.** The converter's inputs all match their
   pins. Its output differs from the pinned file only in torch's `.data/serialization_id` record, whose first 20
   digits hash the record names in the iteration order of a C++ `std::unordered_set`, which depends on the C++
   standard library (libstdc++ here, libc++ on macOS). `section1/idcheck/fold_stdlib.cpp` reproduces the Linux
   digits; `libcxx_id.py` emulates libc++, rewrites only that 40-byte record and its CRC fields (27 bytes, none in
   weights or pickle) and yields SHA-256 `e30b0d787e3fa85669b8594801f61a03291455cade9899aa89131c24e6fc5fb8`,
   the tracked pin. That file was used for sections 1, 2 and 4. No pin or metadata file was edited; the conversion
   block of the task, as written, still fails here.
2. **`pilot.patch` does not apply with GNU patch 2.7.6 and `-F 0`** (section 3, attempt 1). Attempt 2 used a
   fresh directory and an exact stand-in that applies the same hunks without fuzz (`section3/attempt1/README.txt`).
3. **The stock simulator's masked softmax depends on NumPy's `exp` kernel.** With NumPy's default (AVX2) kernels
   on this PC there is no difference between the stock simulator and the serial-softmax companion at any of the
   Mac's five points. With the AVX2 kernels disabled the Mac's five differences reproduce exactly, and in all
   eight full-batch runs the hardware equals the companion and differs from the stock simulator
   (`section3/RESULTS.md`).
4. **On GPT-2 124M the hardware is not bit-identical to the golden model: its GELU differs inside the documented
   band, and in some steps that reaches the outputs, at batch 1 and at batch 16.** The hardware GELU is up to 3
   FP16 units from the golden model's (`_OPCODE_ULP_BAND = {0x1B: 3}`); every other operation is exact. In every
   124M step some GELU output words differ inside that band.
   - In most steps the difference stays in scratch memory: the logits equal the golden model's in both steps
     of section 1, logits and cache in the three replay steps of section 2 (all batch 1), and logits and cache in
     14 of the 18 batch-and-position cases of section 4. Single-row
     programs store sixteen buffer rows per spilled tensor, so copies of those GELU words also sit in unused rows
     of later tensors; that is what the section 1 test's "first divergence at `block0_fc2`, exact class" points
     at (`section1/RESULTS.md`).
   - In 4 of the 18 cases of section 4 a GELU difference changes a rounding in the next layer and the difference
     reaches the outputs: batch 1 at position 254, batch 16 at positions 0, 63 and 255. There every stored
     logits row differs from the golden model's (largest logit difference 1.375, 0.72, 5.0 and 1.5), and 5,788
     to 33,805 cache bytes differ by up to 5 steps. The most likely token changes in 2 of the 34 affected rows,
     both where the golden model's two best tokens were level or 0.008 apart. **These are numerical
     discrepancies against the plain golden model, not passes against it.** Which reference matched: the plain
     golden model did not; the golden model with the hardware's own GELU outputs substituted (nothing else
     changed) reproduces the hardware's complete memory image bit for bit, with every substituted value within
     the band. The result is the same on every schedule and runner build. Counts per step are in
     `section4/RESULTS.md`.
   - The section 4 driver therefore accepts a step only on that second comparison and records the first
     (driver versions below; method checked on three replay steps in `section2/RESULTS.md`).
5. **Tool limits met along the way** (none changed): the co-simulation helper gives each RTL program 1,800 s and
   the replay tool 1,200 s per step, so 124M programs need a fast core; `check_long_rounding.py --all` exits 1
   on this PC under default kernels because there is nothing to isolate.

## How the work was run

- Every job ran through `scripts/sup.py`: one process group, pinned to one CPU, one numerical-library thread,
  wall-time limit, peak-memory and disk sampling, and a kill switch at the 10 GiB hard stop.
- **Departure from "one heavy job at a time".** The user asked for the work to go faster within the disk cap.
  From 2026-12-30 23:10 (+0500) jobs ran side by side through `scripts/pool.py`: each still single-threaded and
  pinned, started only on an idle core (a performance core only if both of its threads were idle, so never
  sharing a physical core with another user's job at start), with projected disk under 7.5 GB and a 12 GiB
  memory reserve. The limit was four jobs, then six from 23:42. For a short while after 23:34 five ran under
  the limit of four, because two queue instances started a job in the same moment (made atomic afterwards).
  Jobs before 23:10 ran strictly one at a time. Cycle counts and all correctness checks are unaffected;
  wall-clock seconds are noisy and depend on the core class (about 115,000 simulated cycles/s on a free
  performance core, about 25,000 on an efficiency core for the 1 GiB runner).
- Known gap of the queue runner: the disk projection of one queue instance does not include jobs started by
  another instance, and with a long list it could start jobs out of list order (`scripts/pool_v1.py`). Both were
  fixed in `scripts/pool.py` before the batch-16 runs: queue F, started with the old version, was told to start
  nothing more after its first two jobs (its 43 "stop file" rows are not failures) and queue M ran the rest.
  Queues N and O ran the four logits-capture reruns beside queue M.
- Jobs at once, computed from the start and end times in `runs/*.json`: at most six of any kind (for 720 s from
  23:42 on 2026-12-30), and at most five batch-16 simulations (for 481 s around 03:22 to 03:33 on 2026-12-31,
  when a capture rerun from queue N overlapped four block runs of queue M); otherwise four batch-16 simulations
  or fewer.
- Memory and swap: the largest process group used 8,560,144,384 bytes (one batch-16 block run), and the peaks
  of the jobs alive at the same moment never summed to more than 37.9 GiB. Available memory read 27 GiB or more
  whenever it was checked; it was not logged continuously. Swap was full (8 GiB) before the work started, from
  other users' jobs, and read the same before and after every job. Wall time, peak memory and sampled disk of
  each job are in `JOBS.md`.
- A fresh directory was used for every attempt; failed attempts are kept (list in `JOBS.md` and in each
  section's write-up).

## Disk

Counted as scratch + this folder + 5,617,730 bytes of earlier ignored files in the checkout. Plan limit
8,000,000,000 bytes, hard stop 10 GiB. **Largest counted total: 6,181,541,954 bytes** (sampled every few
seconds by the job supervisors; last line of `JOBS.md`). The plan limit was never exceeded.

Cleaned during the run, after their checks: the torch 2.11 environment, the `model.safetensors` download,
precompiled-header files of finished builds, the replay tool's per-step memory dumps and the quality tool's
exported data image and logits (digests in `section2/rtl-replay/all_files.sha256` and
`section2/quality/all_files.sha256`), and the verified checkpoint after the last job that reads it (digest in
finding 1).

Cleaned at the end: the two worktrees with their builds, the model payload (`payload_ptq.pt`, SHA-256
`5905935c…94e7` in `section4/records/model/setup.json`), the software cache checkpoints, the simulator builds
and all run directories. All of it is reproducible from the scripts and listed with its digests in
`scratch_removed_manifest.tsv.gz`. The worktrees were removed through `git worktree remove`; afterwards the
checkout is on `main` at `71e8bf0`, clean, with no new branch, tag or stash.

What remains on disk from this task is this folder (about 42 MB). No file of this task was found elsewhere:
nothing newer than its start in the pip, Hugging Face or torch caches, in the borrowed Python environment or in
the checkout, whose ignored files are still 5,617,730 bytes.

## Reproduction, in order

All scripts are in `scripts/`; each sources `env.sh` (paths, revisions, thread limits) and is run as
`python scripts/sup.py NAME --cpu N -- scripts/SCRIPT ARGS`, or through a queue file in `pool/`.

| Step | Script | Notes |
|---|---|---|
| Worktrees, versions, ledger | `00_setup.sh` | two detached worktrees, nothing else touched |
| Fetch `model.safetensors` | `01a_fetch_weights.sh` | only that file |
| Convert | `01b_convert.sh` | fails on Linux, see finding 1 |
| Verify and link the pinned checkpoint | `01d_verify_checkpoint.sh` | SHA-256 against both tracked `.pt.json` files |
| Section 1 test per worktree | `01e_124m.sh stock`, `01e_124m.sh current` | the task's `make` and `pytest` lines, verbatim |
| Section 1 detail | `01f_detail.sh TREE [SUFFIX]` | `section1/driver/detail_124m.py` |
| Section 2 gate, replay, collection | `02a_quality.sh`, `02b_replay.sh`, `02c_collect.sh` | the task's two commands, verbatim; then `section2/driver/replay_scratch_diff.py` |
| Section 3 | `03a2_small_prepare.sh`, `03b_small_jobs.sh`, `03c_rounding.sh`, `03e_exp_path.sh`, `03f_fullbatch_control.sh`, `03d_collect.sh`, `03g_collect_exp.sh` | per `experiments/evaluation/README.md` |
| Section 4, preparation | `04a_pilot_prepare.sh`, `04b4_tiny_selftest_v3.sh`, `04c_build_1g.sh`, `04d_gpt2_setup.sh`, `04e_gpt2_plan.sh`, `04e2_scale_lookups.sh`, `04f_gpt2_reference.sh`, `04j_preflight.sh` | patched copy and its checks, driver self-test, the three 1 GiB runners, model payload, compile plans, software histories and checkpoints, software pre-check |
| Section 4, hardware runs | `04g_gpt2_run.sh BATCH SCHEDULE BLOCK` (blocks 0 to 3); queue made by `04i_make_queue.py`, run by `pool.py` | one fresh attempt directory per run; 48 block runs |
| Section 4, logits captures | `04m_logits_capture.sh MODEL BATCH SCHEDULE BLOCK POSITIONS NAME` | reruns one block keeping both logits sets (`section4/driver/logits_capture.py`) |
| Section 4, collection | `05_collect_section4.sh`, `06_compress_differences.sh`, `07_preserve_extras.sh` | driver summary, records, tables (`04n_report.py`), `RESULTS.md`; gzip of the difference records; last small copies from scratch |
| Job table | `99_jobs_table.py PACKAGE_DIR` | writes `JOBS.md` |

Scripts kept for the record but superseded: `01c_torch211_env.sh`, `03a_small_prepare.sh`, `04b_tiny_selftest.sh`,
`04b2_tiny_selftest_v2.sh`, `04b3_tiny_v2_finish.sh`, `04h_queue.sh`, `04k_b1_v2_aside.sh`, `pool_v1.py`. Helpers:
`status.sh`, `watch.sh`. `task_prompt.txt` is the task text this package answers.

## Section 4 driver versions

`section4/driver/s4.py` is a local driver built on the repository's compiler, golden simulator and experiment
code; it changes no production hardware, instruction set or reference.

| Version | File | What changed | Used for |
|---|---|---|---|
| 1 | `s4_v1.py` | hardware memory image must equal the golden model's, byte for byte | small-case self-test (passed); first batch-1 runs (failed on finding 4, kept) |
| 2 | `s4_v2.py` | when the image differs: outputs must still be equal or explained, and the golden model with the hardware's GELU outputs substituted must reproduce the hardware image bit for bit, with every substituted value inside the documented band; no check removed | small-case self-test again (identical step results to version 1); batch-1 block 0 (kept under `steps_v2`) |
| 3 | `s4.py` | no change to any check: every step records the driver file's SHA-256, evidence is written even if the analysis stops, and a software-only pre-check command was added | small-case self-test a third time (identical step results); all GPT-2 124M results reported |

The self-test compares the driver on the two-layer synthetic model against the attention experiment's own
records (40 hardware steps equal in program, input cache, logits, cache, cycles and counters) and includes a
negative control that must fail.
