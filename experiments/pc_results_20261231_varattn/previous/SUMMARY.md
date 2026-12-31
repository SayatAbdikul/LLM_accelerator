# Earlier simulator tests: what the kept reports say

The work directory of the earlier simulator tests was scratch and was removed once its reports had been
copied into the simulator-test package. The eight reports below are that package's copies (its
`SHA256SUMS` verifies). They hold no paths, so they are copied unchanged into `reports/`. Nothing here was
rerun, and no number is taken from an expected value: where a historical control exists it is shown next
to what was measured.

| Report | Name in the work directory | Kind | Passed | Seconds |
|---|---|---|---|---|
| `reports/test1_replay_software.json` | replay_software.json | software only | True | 507.2 |
| `reports/test1_replay_vs_archive.json` | replay.json (run with the optimized GCC runner, compared with the archived report) | hardware | True | 805.2 |
| `reports/test1_replay_vs_parent.json` | replay.json rerun in reuse mode against the original simulator's report | comparison of two hardware replays | True | 2.9 |
| `reports/test2_vector_software.json` | vector_software.json | software only | True | 1,901.7 |
| `reports/test2_vector.json` | vector.json | hardware | True | 793.4 |
| `reports/test2_vector_final.json` | vector.json rerun in reuse mode with the final harness | re-check of the stored hardware records | True | 1.4 |
| `reports/test2_time.json` | time.json (default output name `time`) | hardware, timing | True | 6,119.4 |
| `reports/test2_time_more.json` | time_more.json (custom output name `time_more`) | hardware, timing | True | 3,783.8 |

The two software-only reports passed, and they are not hardware passes: they stop before the simulator runs.
The hardware passes are `test1_replay_vs_archive.json`, `test2_vector.json`, `test2_time.json` and
`test2_time_more.json`.

Every report that names its source gives revision `400229d` for both the checkout and its `rtl/` and
`software/` trees. Runner digests in the reports equal the build records.

## Test 1, three-step replay

| Step | Cycles measured | Historical control | Logits and whole cache exact |
|---|---|---|---|
| 0 | 32,378,793 | 32,378,793 | True |
| 1 | 34,166,338 | 34,166,338 | True |
| 2 | 34,166,625 | 34,166,625 | True |

Replay exit status 0, 2 hardware-to-hardware cache
links. Every program, data dump and cache digest equals the archived report's and the original simulator's,
with no differing counter.

| Build | Runner SHA-256 | Job time (s) | Peak memory, simulator (MiB) | Peak memory, Python (MiB) |
|---|---|---|---|---|
| Original simulator (525cc46), GCC | `b67157fc859f581d…` | 826.7 | 1,790 | 1,599 |
| Optimized simulator (400229d), GCC | `cead58fed039fff1…` | 805.5 | 364 | 486 |
| Clang | | MISSING: not run | | |
| Profile-guided | | MISSING: not run | | |

## Test 2, vector schedule, positions 510 and 511

Position 511: program `6ec644e9fba8a85f9bfff762e749d3e58d3653b4abdcfb4c58a9b17fc6bc3e61`, 43,172,550 cycles,
2,304 vector dispatches, 5,677,056 vector busy cycles;
all four equal the historical controls. Position 510: 43,167,964 cycles.
The driver's table equals the archived table in all 42 compared columns, and the block record
equals the archived record (host times, host memory and runner identity left out).

## Position 511 on every build

Same program and input in all 30 runs (18 in `time.json`, 12 in `time_more.json`); every run gave
the reference data dump and the same counters.

| Build | Kind | Runner SHA-256 | Samples | Wall seconds, each | Median | Fastest | Peak memory (MiB) |
|---|---|---|---|---|---|---|---|
| `parent-gcc` | original | `b67157fc859f581d…` | 5 | 381.1, 375.8, 528.9, 400.3, 361.8 | 381.1 | 361.8 | 3,200 |
| `new-gcc` | optimized | `cead58fed039fff1…` | 5 | 370.5, 365.0, 425.8, 362.7, 356.1 | 365.0 | 356.1 | 645 |
| `new-clang` | optimized, Clang | `57702157368baf93…` | 5 | 308.1, 310.0, 343.7, 312.3, 302.3 | 310.0 | 302.3 | 644 |
| `new-clang-O2` | optimized, Clang, the PGO build's flags without a profile (control) | `c68e8f1b3181681d…` | 5 | 307.7, 324.6, 334.6, 307.3, 302.3 | 307.7 | 302.3 | 644 |
| `new-clang-pgo` | optimized, Clang, profile-guided (trained on the README's small program) | `40b25fd591f1de6d…` | 5 | 308.4, 270.7, 288.8, 266.8, 266.9 | 270.7 | 266.8 | 645 |
| `new-clang-pgo-vector` | optimized, Clang, profile-guided (trained on a small vector program) | `e157c3f8a31486c4…` | 5 | 272.3, 272.8, 317.2, 268.8, 268.5 | 272.3 | 268.5 | 644 |

Missing: the original simulator was built with GCC only (no Clang and no profile-guided build of it), and
no profile-guided GCC build exists. Wall times are from a shared PC and single samples differ by 10 to 40
percent with its load.

The runner rebuilt for this run from `c4eb083` with GCC has SHA-256 `cead58fed039fff1249180c136002ea7d5094b51418b051f1ac4e53cc905d0db`:
byte-identical to the earlier optimized GCC runner.

Checks of these reports against each other: all hold.
