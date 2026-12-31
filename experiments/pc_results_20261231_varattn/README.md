# Variable-length attention on trained GPT-2 124M: results package (compact copy)

## About this copy

This folder is a compact copy of a local results package made on the Linux PC on 2026-12-31 and 2027-01-01.
The run itself committed, pushed and uploaded nothing and changed no tracked file of the repository; this copy
was added to the repository afterwards, on 2027-01-01, on request. `REPORT.md` is the package's own report,
unchanged. Where it says that nothing was committed and that `main` stayed at `c4eb083`, it describes the run.

- **What was run:** the fixed vector schedule, `CompilerOptions(qkt_vector=True, variable_attention=False)`,
  against the variable one, `CompilerOptions(qkt_vector=True, variable_attention=True)`, on the trained GPT-2
  124M checkpoint (`weight_only_int8_quarot`, batch 16, 512-key window), through an external wrapper around the
  archived driver `experiments/pc_results_20261230/section4/driver/s4.py`, with one 1 GiB vector runner for
  every step.
- **Tree that was tested:** `c4eb083` with the difference to `ba01f95` applied. That tree is exactly the tree of
  commit `ba01f95` (git tree `e7b2df36c72778c73d1e75d78ae780673122bf61`).
- **Not verified:** the task pinned a patch file by SHA-256. That file was not on the PC, so its digest was not
  checked; see "Missing or not verified" in `REPORT.md`.
- **Not a quality result:** equal outputs of the two schedules do not show trained batch-16 quality.
- **In this copy (126 files, about 0.9 MB):** this README; `REPORT.md` and `COMMANDS.md`; the per-step table and
  the machine-readable comparison (`results/`, with the archived driver's own summary and the early result
  after the first block); the wrapper and the independent verifier (`wrapper/`); the stage scripts
  (`scripts/`); the setup records (`setup/`); tool versions, revisions and the final state (`host/`); the
  self-test of wrapper and verifier with its negative control (`selftest/`); the checks made on the earlier
  simulator-test reports, with sanitized copies of those reports (`previous/`); plans, step records, per-step
  observations, the software history record and the model setup records (`records/`); the supervisor's job
  records and disk ledger (`resources/`).
- **Left in the local package** (261 files, about 15 MB; its ZIP is 1,617,873 bytes, SHA-256
  `cdf1ee6d9db03f66b7890f5551e988b913283ac2a85699106fb62b37e536a999`): the attempt records with the
  byte-level difference listings (`records/attempts/`), the table of the 16,128 resizable instructions
  (`records/plan/sites_b16_variable.json`), the job logs (`resources/logs/`), `SHA256SUMS`, and the patch as
  applied (`patch/`; it is `git diff --full-index --binary c4eb083 ba01f95`, with its SHA-256 in
  `setup/patch_identity.txt`). `REPORT.md` and `COMMANDS.md` name those files by their path in the package;
  such paths do not resolve here.
- **Never in the package:** weights, program images, data dumps, stored logits and caches, token ids. Lists of
  token ids in the records are replaced by their count and, for longer lists, a digest.
- **Changed for this copy:** `scripts/env.sh` takes the machine paths from the environment (`TACCEL_REPO`,
  `TACCEL_SCRATCH`, `TACCEL_PKG`, `TACCEL_ARCHIVE`, `TACCEL_PREVIOUS`, `TACCEL_PYTHON`,
  `TACCEL_OSS_CAD_SUITE`) where the package shows placeholders. `TACCEL_PKG` must be a writable copy of this
  folder outside the repository, because job records and logs are written into it. Every other file is as in
  the package, where local paths and names already read `<repo>`, `<scratch>`, `<session-scratch>`,
  `<results>`, `<patched-tree>`, `<pinned-tree>`, `<pc-results-20261230>`, `<sim124m-results>`, `<python>`,
  `<python-env>`, `<oss-cad-suite>`, `<home>`, `<user>` and `<host>`.

## Results in brief

Chip cycles are counters of the simulated design. They do not depend on the host.

| Position | Live keys | Fixed cycles | Variable cycles | Fixed / variable | Fewer cycles |
|---|---|---|---|---|---|
| 0 (prefill) | – | 46,191,466 | 46,191,466 | 1.0000 | 0 % |
| 1 | 2 | 40,822,471 | 24,378,055 | 1.6746 | 40.28 % |
| 2 | 3 | 40,827,082 | 24,382,666 | 1.6744 | 40.28 % |
| 62 | 63 | 41,103,576 | 26,268,504 | 1.5647 | 36.09 % |
| 63 | 64 | 41,108,167 | 26,273,095 | 1.5646 | 36.09 % |
| 254 | 255 | 41,988,309 | 33,511,125 | 1.2530 | 20.19 % |
| 255 | 256 | 41,992,904 | 33,515,720 | 1.2529 | 20.19 % |
| 510 | 511 | 43,167,964 | 43,167,964 | 1.0000 | 0 % |
| 511 | 512 | 43,172,550 | 43,172,550 | 1.0000 | 0 % |
| **8 decode steps** | | **334,183,023** | **254,669,679** | **1.3122** | **23.79 %** |

- Logits and the complete KV cache are byte-identical between the two schedules at all nine positions.
- At positions 510 and 511 both schedules ran the identical program, with every counter equal.
- The fixed schedule's rows equal the archived `experiments/pc_results_20261230/section4/summary/steps.csv`.
- 381 checks ran and none failed. The full tables, the acceptance checks and the open items are in `REPORT.md`.
