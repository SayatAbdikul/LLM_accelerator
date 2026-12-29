# TACCEL current project status

**Audited:** 2026-10-13; verification sections added 2026-12-28
**Code basis:** `ffd71e8` plus the numerical-quality implementation working
tree for the October sections; `584e33c` for the December sections
**Physical-gate audit:** 2026-10-15 on `94cc802` plus the physical-gate implementation working tree
**Primary target:** GPT-2 124M W8A16 causal-decoder inference

This file is the current state-of-truth for project capability and measured
status. Dated roadmaps under `docs/` remain experiment records.

## December verification hardening (2026-12-28)

This section records the verification work on branch `verification-hardening`,
commits `435e6ab` through `584e33c` on top of `94cc802`. The branch was
pushed on 2026-12-28 and fast-forwarded into `main` the same day, after the
CI workflow added by `d3d23a9` had passed its default and its nightly jobs
once each ([First CI run](#first-ci-run)). Unless a line
names Verilator 5.055 or the CI runner, results come from one development
host with Verilator 5.037, g++ 13, Python 3.12 and torch 2.15. Every count names the commit it was measured at. The October
sections below are unchanged except where a correction carries this date.

`make -C rtl/verilator verify` is now the single entry point: `verify-rtl`
(every native bench in the Makefile) plus `verify-cosim` (the mode-1 program
runner, the tiny fixture and the required pytest profile). Commands, options
and skip semantics are in [the RTL testbench guide](../rtl/TESTBENCHES.md).

### What the audit found at `94cc802`

- Four documented targets did not build with Verilator 5.037:
  `run_program_synth`, `run_program_noovl`, `test_dma_buffer` and
  `test_fetch_buffer` (an unsized `-G` override of a `parameter bit`, which
  is a `WIDTHTRUNC` error under `-Wall`). The mandatory RTL-versus-golden
  runner could not be built as documented on this host.
- With the runner built through a workaround, the required profile passed 537
  tests with 244 deselected from 781, as the October text says. Six of the
  537 executed RTL, and all six ran all-zero transformer weights (next
  subsection).
- No simulation was built the way synthesis builds the design: the ASIC, FPGA
  and `synth-check` flows define `SFU_SYNTH_NO_DPI`, and no Verilator build
  did (defect 2 below).
- The QKT replay and padded benches printed "0 / 0 tests passed" and exited 0
  when their external dataset was absent.
- A hand audit injected 15 one-line RTL bugs, one at a time. Some gate caught
  12 of them; `make all` caught 3, the required pytest profile 4, and an
  end-to-end co-simulation on non-zero weights 7. Nothing caught three
  (`mul_tie`, `i32_trunc`, `sram_coll`).

### Zero-weight history of the mandatory co-simulation

The default tiny fixture (`train_tiny_fixture.py`, `weight_scale=0.0`) has 0
of 393,216 attention and MLP weights non-zero. All biases and the position
embedding are zero; only `wte`/`lm_head` (132 non-zero values) and the
LayerNorm gains carry data. Until `c9b22a7` every mandatory RTL-versus-golden
comparison ran on those weights, so every QK^T score, MLP input and GELU
output it compared was zero. Those comparisons established sequencing,
capture and KV threading. They did not exercise attention or MLP arithmetic.
This applies to every earlier "tiny co-simulation passes" statement in this
repository, including the ones below.

The default fixture is unchanged. Since `c9b22a7` the required profile also
puts these through the same comparison:

- seeded random weights at scales 0.02 and 0.2: a prefill and four
  teacher-forced decode steps, every captured node within its frozen band,
  logits bit-equal;
- a d128/l2 model trained for 120 steps inside the test session, same gate;
- batched decode at B=16 and B=32 and a 16-token dense prefill chunk at scale
  0.2, byte-identical logits;
- a guard that fails when the compared golden activations are zeros, with a
  negative control that the zero-weight fixture trips it.

Unmodified RTL matched the golden model on these weights when they were first
run. The GELU distance measured there is at most 1 FP16 ULP at scale 0.02 and
3 ULP at scale 0.2, against the frozen band of 3. Thirteen required tests now
execute the RTL runner (six before). A contract test pins that number, and
the `rtl` marker it counts is enforced from the runner launches each test
actually makes. The trained weights differ in the last bits between machines,
so no hash of them is pinned.

### Measured results

The rows marked `584e33c` are from one pass on Verilator 5.037:
`make -j8 -k -Otarget verify` from `make clean` (exit status 0 in 426 s of
wall time, a 3622 MB build tree afterwards, no change to any tracked file),
followed by the manifest check and a read of the cycle counts. The
`pytest -m rtl`, lint and `verify-xinit` rows were measured separately.

| Gate | Result | Measured at |
|---|---|---|
| `make verify`, whole target | exit status 0 | `584e33c` |
| `test_decode` | 46/46 | `584e33c` |
| `test_control` | 67/67 | `584e33c` |
| `test_dma`, `test_dma_buffer` | 59/59 each | `584e33c` |
| `test_helpers`, `test_helpers_synth` | 19/19 each | `584e33c` |
| `test_sfu`, `test_sfu_synth`, `test_sfu_helper_synth` | 23/23 each | `584e33c` |
| `test_ln_quality` | 512/512 vectors on each of its two builds (without the optional captured case that made it 513 in October) | `584e33c` |
| `test_systolic` | 9/9 | `584e33c` |
| `test_fetch_buffer`, `test_fetch_no_buffer` | 7 cases each | `584e33c` |
| `test_addr_raw_hazard` | 7/7 | `584e33c` |
| `test_systolic_array_chained` | 4/4 | `584e33c` |
| `test_systolic_chained` | 7/7 | `584e33c` |
| `test_accum_snapshot_readback` | 2/2 | `584e33c` |
| `test_systolic_query` | 1/1 | `584e33c` |
| `test_systolic_qkt_basic` | 3/3 | `584e33c` |
| `test_systolic_qkt_replay`, `test_systolic_qkt_padded` | SKIPPED (not a pass): the external dataset is not on this host | `584e33c` |
| `test_systolic_vectors` | 392/392 generated cases (623 MATMULs) | `584e33c` |
| `test_sfu_vectors` | 1391/1391 generated cases on each of three builds, 23,513 value checks per build | `584e33c` |
| `test_sva_scenarios` | 388/388 runs, and the canary stops on `a_selftest_canary` | `584e33c` |
| `test_fp32_add` | 6,000,702 checked, 0 mismatches | `584e33c` |
| `test_fp32_div` and `_p3` to `_p6` | 10,000,960 checked each, 0 mismatches | `584e33c` |
| `test_fp32_sqrt`, `_p3`, `_p4`, `_p6` | 10,004,130 checked each, 0 mismatches | `584e33c` |
| `test_fp32_exp_p18` | 17,671,380 checked, 0 mismatches, 0 envelope violations | `584e33c` |
| `test_fp32_gelu_p33` | 9,486,117 checked, 0 mismatches, 0 envelope violations | `584e33c` |
| `test_fp32_mul` | 13,667,785 checked, 0 mismatches | `584e33c` |
| `test_fp16_to_fp32` | all 65,536 inputs, 0 mismatches | `584e33c` |
| `test_fp32_to_fp16` | 11,393,272 checked, 0 mismatches | `584e33c` |
| `test_i32_to_fp32` | 12,086,438 checked, 0 mismatches | `584e33c` |
| `test_fp32_quantize_i8` | 178,784,061 checked, 0 mismatches | `584e33c` |
| `make verify-cosim` (required pytest profile) | 738 passed, 220 deselected | `584e33c` |
| `pytest -m rtl` against the as-synthesized runner | 13 passed, 1 skipped (the opt-in GPT-2 124M test) | `584e33c` |
| Tiny co-simulation cycles (prefill; two decode steps) | 176,020; 171,852 and 171,868, the same as at `94cc802` | `584e33c` |
| Frozen reference manifest | 73 files verified | `584e33c` |
| Lint of `taccel_top` with the checker: both engines in mode 0, only the SFU in mode 1, only the helper in mode 1, both in mode 1, and both in mode 1 with `SFU_SYNTH_NO_DPI`; and without the checker, both in mode 1 with the define | 0 warnings on Verilator 5.037 and 5.055 | `584e33c` |
| `make verify-xinit` | 15 benches, 5 runs each: 75/75 pass (Verilator 5.037, 305 s) | `584e33c` |

The `test_fp32_gelu_p33` counters printed in the `584e33c` run are: 9,486,117
bit-exact comparisons (the legacy stream of 8,526,144 plus 959,973 envelope inputs),
2,335,251 independent positive-tail checks, 9,472,540 finite-input checks,
19,483,761 exact 33-stage valid checks and 13,573 independent NaN-input
checks. Since `0ac7c73` the bench draws its stimulus from raw `std::mt19937`
words and fails if its totals differ from the values written in its source.
The October figures quoted further down are older and two of them did not
reproduce: at `94cc802`, before any change of this work, the bench printed
2,285,811 positive-tail checks and 18,523,722 valid checks on this host,
where the October text has 2,285,857 and 18,522,288. The other three counters
(8,526,144, 8,514,615 and 11,527) reproduced. The October bench drew its
stimulus through `std::uniform_real_distribution` and
`std::uniform_int_distribution`, whose output is implementation-defined; that
is consistent with the difference but was not established as its cause.

Since `0ac7c73` the exp and GELU benches also check the pipeline against an
independent host reference inside a measured, frozen envelope, not only
against their combinational parent:

- `fp32_exp_p18` against binary64 `exp()`: normal results at most 3.018209
  ULP and 2.543204e-07 relative (frozen bounds 3.019 ULP and 2.544e-07); tiny
  results at most 1.999935 × 2^-149 (frozen bound 2.000 × 2^-149).
- `fp32_gelu_p33` against the binary64 tanh formula: a frozen bound per input
  band (the widest is [-10, -9): 315.611095 ULP measured, bound 315.612;
  [0, 1): 2.883081 ULP). Over all 63,488 finite FP16 inputs the FP16 result
  is the reference code for 63,480 and one code away for 8.

These envelopes are regression bounds measured on this RTL. They are not ISA
bands and change no frozen band.

### Verilator versions

- At `24d7ab3` every native target built warning-free and passed on Verilator
  5.037 and 5.055 with identical counts. Before that commit 5.055 rejected
  the design (`SIMILARNAME` on a local `E` next to `e`) and no longer exposed
  18 internal signals that two benches read.
- At `ffb3e1a` `verify-xinit` ran on both versions (75/75 on each).
- At `584e33c`, on 5.055, every `verify-rtl` target was built and run in a
  source-only copy of the commit, in 25 groups of targets with the build
  directory emptied between groups, and not as one `make verify`. Every group
  exited 0 with no Verilator warning, and every count equals the 5.037 row of
  the table above, including the ten 1-ULP masked-softmax elements.
  `run_program`, `run_program_synth_nofetch` and `run_program_noovl` were
  built the same way (exit 0, no warning).
  The required pytest profile against a 5.055 `run_program_synth` gave 738
  passed, 220 deselected, and the tiny co-simulation retired on the same
  cycles (176,020; 171,852; 171,868) with no divergence.
- At `584e33c`, on 5.055, `coverage` ran (below) and lint is clean in the
  configurations of the table. On the development host `verify-xinit` and
  the bug table were run on 5.037 only at this commit; CI ran both on 5.055
  ([First CI run](#first-ci-run)).
- A failed assertion ends the process through SIGABRT (status 134) on 5.037
  and with status 1 on 5.055. The text is on stdout in both.

### First CI run

The first run of `.github/workflows/verify.yml` was on `124af75`, which
differs from `584e33c` in documentation only. It ran on a GitHub-hosted
`ubuntu-24.04` runner with 4 CPUs: g++ 13.3.0, Verilator 5.055, Yosys
0.71+77, sv2v v0.0.13, torch 2.16.0+cpu and NumPy 2.5.5. The three default
jobs passed:

- `rtl` (`make -k -j4 verify-rtl`, about 11 minutes): every native bench
  passed with the counts of the table above, including the ten 1-ULP
  masked-softmax elements. The QKT replay and padded benches printed
  "SKIPPED (not a pass)" there too.
- `cosim` (about 4 minutes): the required profile gave 738 passed, 220
  deselected, and the tiny fixture generated on the runner matched its
  pinned payload hash.
- `elaborate` (about 5 minutes): `synth-check`, `yosys-asic` and
  `yosys-fpga` each ended with "Found and reported 0 problems", at 55,432,
  55,432 and 55,433 cells. These are the first `sv2v` and Yosys runs of the
  SFU as changed by `584e33c`. Yosys warns "converting real value
  0.000000e+00 to binary 0" once for every `<= 0.0` reset assignment of an
  FP32 register in `sfu_engine.sv`; those assignments are the same at
  `94cc802`.
- Both pinned downloads (oss-cad-suite and `sv2v`) passed their SHA-256
  check on the runner.

The nightly jobs do not run on an ordinary push. They ran once, together
with the default jobs, on `54e097c` (also documentation only over `584e33c`),
started by the `[ci nightly]` marker in that commit's message. Every job
passed, on Verilator 5.055:

- `mutation`: 38 jobs, one per entry of the bug table. Each log shows its
  bug caught and its gate green on the unmodified sources.
- `xinit` (about 9 minutes): 15 benches, 5 runs each, 75/75.
- `coverage` (about 56 minutes): all 19 benches passed, and the totals equal
  the local run's: lines 3921/4347, branch arms 876/1071, toggle points
  63289/89042.

The `schedule` and `workflow_dispatch` triggers exist only once the workflow
is on the default branch and had not fired when this was written.

### Defects found and fixed

RTL defects. The golden model was not changed for any of them, and no frozen
band was changed.

| # | Defect | Found by | Fixed in |
|---|---|---|---|
| 1 | HALT entered the terminal state while the DMA, systolic, SFU or helper engine was still running. `done` rose before the program's side effects were complete, and a fault raised by that engine afterwards was never reported. | the new Port A / Port S collision tests | `0199214` |
| 2 | In the configuration synthesis builds (`SFU_SYNTH_NO_DPI`, both engines in mode 1) DEQUANT (`0x17`, `0x1E`) never captured ACCUM, so it dequantized zeros, and QUANT and `0x1E` read the scale register as raw FP16 bits. Two `` `ifndef SFU_SYNTH_NO_DPI `` regions were on the mode-1 path. | building the benches with the define | `584e33c` |
| 3 | SFU numerics: the INT32 to FP32 conversion at the DEQUANT capture truncated in the reference capture (visible for an accumulator magnitude of 2^24 or more) where the golden model rounds to nearest-even; a -0.0, infinite or NaN scale register was not decoded exactly; in the reference (DPI) build a NaN input to QUANT saturated and a QUANT product of magnitude 2^31 or more got the wrong sign. | the generated SFU vectors | `584e33c` |
| 4 | DEQUANT (`0x17`) issued one unused Port-B read past its scale table. The data was never captured, but the read left WBUF when the table ended on the last row. | assertion `a_sram_b_oob_faults` | `584e33c` |
| 5 | MATMUL with both operands in WBUF and more than one K tile computed a wrong product with no fault. A destination outside ACCUM that overlaps an operand was also wrong, and an operand in ACCUM ran although the golden model refuses it. These now fault with `FAULT_UNSUPPORTED_OP`. | the assertion checker on unmodified RTL | `ffb3e1a` |
| 6 | A transposed LOAD that is not a whole number of 16-row stripes, or has more than 64 columns, never terminated (reading DRAM far outside the transfer) or completed with wrong data. It now faults with `FAULT_UNSUPPORTED_OP` before any DRAM read. | the assertion checker on unmodified RTL | `ffb3e1a` |
| 7 | The six retired generation-1 SFU opcodes faulted with `FAULT_BAD_BUF` (5); the ISA specification and the golden model say `FAULT_ILLEGAL_OP` (1). | the new control tests | `a3252ca` |

Evidence for defect 2 on unmodified RTL built as synthesis builds it: the SFU
bench fails `g2_dequant_accum_fp32` with 1024 elements outside the band and
an all-zero output; 948 of the 1391 generated SFU vectors pass; the tiny
co-simulation first diverges at `lm_head` (pc 1583, RTL 0.0, golden
11.265625); all 13 RTL-executing required tests fail. Cycle counts are
identical with and without the define, so no cycle-count comparison could
have shown it. Every RTL result recorded before `584e33c`, in this file and
in the other reports, was obtained on a build without the define: a variant
of the design that no synthesis flow builds.

For defects 5 and 6 the compiler emits neither pattern: all 8 MATMUL emit
sites use ABUF, WBUF, ACCUM, and the one transposed-LOAD site emits whole
stripes with at most 64 columns. A scan of five compiled bundles found 1366
MATMULs and 5406 LOADs, 768 of them transposed, all in the executable forms.

Build, bench and tool defects:

- Four targets did not build on Verilator 5.037 (`435e6ab`), and 5.055
  rejected the design and two benches (`24d7ab3`).
- A QKT bench that skipped every case reported success. It now exits 77 and
  the Makefile prints "SKIPPED (not a pass)" (`435e6ab`).
- The exp and GELU benches compared the pipeline only against its
  combinational parent, so a defect shared by both passed (`0ac7c73`).
- Tracked fixture metadata held an absolute path and a `torch.save` file
  hash, so generating the tiny fixture rewrote a tracked file (`c9b22a7`).
- `test_speculative_decode` pinned a batch-16 bundle hash that `94cc802` had
  changed (softmax-scale fallback 6/127 to 1/127; data bytes only, logits
  identical). Re-pinned in `c9b22a7`.
- The co-simulation and benchmark tools showed only the tail of the runner's
  stderr; Verilator prints a failed assertion on stdout (`865d27e`).
- The exp, GELU and multiplier RTL headers quoted stale accuracy figures and
  a deleted bench (`fd732d3`, comments only).
- The bench harness left the AXI slave-side inputs undriven during reset, and
  `test_accum_snapshot_readback` dropped its plusargs. Both were found by
  `verify-xinit` (`d3d23a9`). `verify-xinit` found no RTL defect.

### Bug-injection table

`software/tools/mutation_probe.py` applies a table of small RTL bugs, one at a
time, to a temporary copy of the sources and reports which make target fails.
The table has 38 entries at `584e33c`; `test_mutation_probe.py` keeps every
entry applicable to the current sources.

- The three bugs that nothing caught in the audit now have a gate:
  `test_fp32_mul` for `mul_tie`, `test_i32_to_fp32` for `i32_trunc`, and the
  collision cases of `test_dma` for `sram_coll`.
- A run of the whole table when it had 25 entries, on the tree before
  `a3252ca`: 18 caught, 5 survived (`sync_sfu`, `ctl_matmul_busy`,
  `dec_store_badbuf`, `dec_attn_reserved`, `rf_addr_lo_clobber`) and 2 were
  caught only by `test_sfu_vectors`, which was then red for other reasons
  (`sfu_maxabs_lane`, `sfu_m_exact_plus1`). Each of the seven got a directed
  test in `a3252ca` and was re-run and caught. That run took about 36.5
  minutes and its work tree peaked at 574 MB.
- Entries added afterwards and run once each: the six that came with the
  MATMUL and transposed-LOAD faults (`ctl_halt_busy`, `ctl_matmul_bufs`,
  `ctl_matmul_wbuf_k1`, `sys_src1_abuf`, `dma_loadt_geom`, `dma_loadt_cols`),
  `ctl_retired_code` and `sync_sys` were caught. `sync_dma` was caught by
  `test_dma`, but through a guard in a test fixture and not through a check
  aimed at it.
- The whole 38-entry table was run at `584e33c` on Verilator 5.037 with
  `--check-baseline`: 38 caught, none survived. All 20 gates that reported a
  catch are green on the unmodified sources. The run took 2799 s and its work
  tree peaked at 574.3 MB.
- In that run the four entries added with `584e33c` were caught as intended:
  `sfu_dql_capture_guard` and `sfu_scale_nodpi_raw` by
  `test_sfu_helper_synth`, the as-synthesized bench, which is the only build
  of the three SFU builds that can see them; `sfu_dq_i32_trunc` and
  `sfu_portb_overread` by `test_sfu_vectors`.
- Each entry ran only the gates its table row names, stopping at the first
  that failed. The table says which gate catches a bug first, not which other
  gates would.

### Baseline red list and what became of it

Measured at `94cc802` with only the build fix applied.

| Item at the baseline | State at `584e33c` |
|---|---|
| Developer profile, 781 tests: 744 passed, 36 skipped, 1 failed in 178 s (the same with `PYTEST_SLOW=1`) | The failure is fixed (next row). No run of the whole developer profile after the baseline is recorded. |
| Failed: `test_speculative_decode.py::test_specdec_is_inert_at_the_default[16]` (pinned bundle hash `fa75a8991ee385b3`, actual `bfefa56c25e54b39`) | Re-pinned in `c9b22a7`; the module is now in the required profile. |
| Skipped, 28 tests: the converted GPT-2 checkpoint is not on this host. They include the two research perplexity gates that the October text records as failing. | Unchanged. Not run; the two gates remain recorded as failing. |
| Skipped, 1 test: GPT-2 124M on RTL (`PYTEST_124M=1`) | Stays opt-in. Not run in this work. |
| Skipped, 3 tests: the d384 fixture is not generated | Unchanged. |
| Skipped, 2 tests: the trained d128 fixture is not generated | Unchanged. The required profile now trains its own 120-step d128 model instead of using that fixture. |
| QKT replay and padded benches: 17 cases skipped, "0 / 0 tests passed", exit 0 | Reported as SKIPPED (not a pass); `REQUIRE_QKT_REPLAY=1` makes it a failure. The dataset is still external and the cases have not run. |
| Warnings in passing tests: the golden model's `simulator.py:867` ("invalid value encountered in multiply") and the compiler's `w8a16_emit/_common.py:43` ("overflow encountered in cast") | Unchanged; recorded only. |

### Coverage baseline (report only)

`make -C rtl/verilator coverage` rebuilds 19 benches with line and toggle
coverage, one at a time and without the assertion checker, and writes
`build/cov/coverage_summary.txt`. There is no threshold. Measured with
Verilator 5.055 at `584e33c`: all 19 benches passed, in 2731 s at 4 jobs; one
instrumented build directory is at most 288 MB and 231 MB of coverage data
stay under `build/cov`.

| Scope | Lines | Branch arms | Toggle points |
|---|---|---|---|
| Total, 28 design files | 3921/4347 (90.2 %) | 876/1071 (81.8 %) | 63289/89042 (71.1 %) |
| `sfu_ln_pairwise.svh` | 34/50 (68.0 %) | 6/8 (75.0 %) | no toggle points |
| `memory/sram_subsystem.sv` | 21/28 (75.0 %) | no branch arms | 4130/4182 (98.8 %) |
| `sfu_g2_compute.svh` | 272/342 (79.5 %) | 79/107 (73.8 %) | no toggle points |
| `fp32/fp32_quantize_i8.sv` | 31/38 (81.6 %) | 10/13 (76.9 %) | 393/490 (80.2 %) |
| `control_unit.sv` | 278/294 (94.6 %) | 44/47 (93.6 %) | 442/946 (46.7 %) |
| `sfu_engine.sv` | 752/832 (90.4 %) | 179/228 (78.5 %) | 4004/8486 (47.2 %) |
| `fp32/fp32_sqrt_p6.sv` | 166/186 (89.2 %) | 27/36 (75.0 %) | 1299/2372 (54.8 %) |
| `taccel_top.sv` | 290/307 (94.5 %) | 119/127 (93.7 %) | 6457/11752 (54.9 %) |
| `fetch_unit.sv` | 55/56 (98.2 %) | 22/22 (100.0 %) | 790/1398 (56.5 %) |
| `memory/register_file.sv` | 39/39 (100.0 %) | 15/15 (100.0 %) | 990/1626 (60.9 %) |
| `blocking_helper_engine.sv` | 729/835 (87.3 %) | 118/161 (73.3 %) | 13089/20400 (64.2 %) |

The rows after the total are the four files with the lowest line coverage and
the seven with the lowest toggle coverage. What the numbers do not cover:

- Twelve files of `core.f` have no coverage point: `taccel_pkg.sv`,
  `fp32_div.sv` and its `_p2` to `_p5` variants, `fp32_sqrt.sv` and its `_p2`
  to `_p4` variants, `fp32_exp.sv` and `fp32_gelu_new.sv`: the package and
  modules that the design under `taccel_top` does not instantiate.
- The standalone FP32 benches are not in the list, so the FP32 files are
  covered only through `taccel_top`.
- `test_sfu_vectors`, the QKT replay binaries and the other `run_program*`
  variants are not in the list. `test_systolic_vectors` and the LayerNorm
  vector runs are opt-in because of their cost and have never completed under
  coverage: stopped runs extrapolate to about 25 minutes and about an hour
  per build on Verilator 5.055.
- Verilator 5.037 gave lines 89.5 %, branch arms 81.0 % and toggle points
  31689/44247 (71.6 %) at `435e6ab` for the 18 benches that existed then, in
  84 minutes. The two versions count points differently (5.055 counts a
  toggle point per bit and direction), so compare numbers only within one
  version.
- At `ffb3e1a`, before the SFU change, the same run gave lines 3913/4339
  (90.2 %), branch arms 872/1067 (81.7 %) and toggle points 62537/88530
  (70.6 %). The summary tool was cross-checked against
  `verilator_coverage --write-info` on that data: 29 files, 0 mismatches.

### Not run

- `make synth-check`, `make -C rtl/asic yosys-asic` and
  `make -C rtl/fpga yosys-fpga` on the development host: `sv2v` is not
  installed there. They ran in CI ([First CI run](#first-ci-run)).
- GPT-2 124M on RTL, the tests that need the converted GPT-2 checkpoint, the
  QKT replay and padded cases, and the whole developer profile after the
  baseline.
- Formal proofs, gate-level simulation, timing analysis and physical
  sign-off. None was in scope.

## Open items and decisions

Open on 2026-12-28. The first group has not been run or verified; the second
needs a decision by the project owner; the third lists known limits of the
new gates. The older list at the end of this file
([Open decisions and work](#open-decisions-and-work)) still applies.

Not run or not verified:

1. The CI workflow has run twice, both times from a push
   ([First CI run](#first-ci-run)). Its `schedule` and `workflow_dispatch`
   triggers have not fired, and its pull-request path (runs only for forks)
   has not been exercised. The SHA-256 it enforces for the oss-cad-suite
   archive matched the download on the runner.
2. The `sv2v` and Yosys gates (`synth-check`, `yosys-asic`, `yosys-fpga`)
   have run on the SFU change of `584e33c` only in that one CI run. They
   check that the design elaborates; no synthesis to a cell library and no
   timing run followed (next item).
3. The new DEQUANT capture path (SRAM read data to `i32_to_fp32` to
   `row_data_q`) has had no timing analysis. A Yosys estimate of the
   primitives alone gives about 3.7k AIG AND gates and a logic depth of 172
   for the four `i32_to_fp32` lanes, and about 650 AND gates for the four
   `fp16_to_fp32` scale decoders. A variant with a register after the
   conversion (one more cycle) is the alternative; it was not built. Every
   fmax and area figure in this repository predates the change.
4. Of the four pinned fixture payload hashes (`provenance.payload_sha256`),
   the tiny fixture's has been reproduced on a second host: the CI runner,
   with torch 2.16.0+cpu and NumPy 2.5.5. The other three have been checked
   on one host only. The payload of the trained d128 fixture depends on the
   torch thread count. Replacing a pin needs `--repin`.
5. The golden model's results depend on the host's NumPy float32 kernels: 235
   GELU FP16 codes differ between the AVX2 kernel and libm. The gates hold
   under both on this host, and they held on the CI runner, whose CPU the
   log does not record. AVX-512 and ARM hosts are otherwise untested.
6. On the development host at `584e33c`, `verify-xinit` and the bug table
   ran on Verilator 5.037 only, and the 5.055 results come from a sweep in
   groups of targets ([Verilator versions](#verilator-versions)). On 5.055
   both ran in CI, where `verify-rtl` also ran as one target
   ([First CI run](#first-ci-run)).

Decisions for the project owner:

7. Masked softmax off its characterized fixture. The frozen policy is 0 ULP,
   established on one fixture. On the generated tiles of `test_sfu_vectors`
   RTL and golden differ by 1 FP16 ULP on 10 of 93,332 visible elements
   (classes `masked_softmax/poison_nf`: 4 cases, 7 elements; `u1`: 1 case, 1
   element; `underflow`: 1 case, 2 elements), identically on all three
   builds. The gate default is `SFU_VECTORS_SOFTMAX_MODE ?= ceiling=1`: a
   regression ratchet at the measured maximum. It is not an accuracy band,
   and the frozen band text is unchanged. With `ceiling=0` the gate fails on
   exactly those ten elements. The decision is whether the ten 1-ULP
   elements are an RTL defect to fix or the band needs a stated scope;
   `SFU_VECTORS_SOFTMAX_MODE=report` (print, never fail) is a one-variable
   change.
8. MATMUL destination rule. RTL now rejects every destination outside ACCUM.
   That includes two placements that matched the golden model before the
   change: (ABUF, ABUF, dst=WBUF) and (WBUF, WBUF, dst=ABUF) with one K tile.
   The narrower alternative, rejecting only a destination that is also an
   operand buffer, would need vector coverage of the non-overlapping forms.
9. The golden model still executes MATMUL placements and transposed-LOAD
   geometries that RTL now rejects; the tables in
   `software/docs/isa_spec.md` list them. The frozen simulator was not
   changed; aligning it needs a freeze amendment.
10. HALT is now an implicit full barrier in RTL. A program that issued HALT
    behind a running engine sees `done` later than before. With idle engines
    the timing is unchanged, and the tiny co-simulation retires on the same
    cycles.
11. Engines keep running after a fault is raised; the control unit does not
    quiesce them.
12. GELU. The RTL constant `C_K_SQRT2PI` is `0x3F4C4229`, one FP32 ULP below
    the golden model's `0x3F4C422A`. A fix is held on the local branch
    `gelu-constant-fix` (one commit on top of this work, not merged). When
    it was measured, on an earlier base, it stayed inside the 3-ULP band but
    did not bring RTL closer to the golden model on this host: 63,117
    instead of 63,118 of the 63,488 finite FP16 inputs were bit-identical,
    and in the co-simulation at weight scale 0.2 four GELU elements moved
    from the golden code to one code away, with identical logits. It was not
    re-run on `584e33c`. The GELU band has no margin: the frozen fixture
    sits at exactly 3 ULP, and so does the co-simulation at weight scale 0.2.
13. NaN sign of an Inf × 0 product in `0x1E`. The golden model and the
    mode-0 build produce FP16 `0xFE00`; the mode-1 primitives produce the
    canonical `0x7E00`. In an uncommitted vector class 6 of 126 cases
    differed (107 elements). The likely cause is the sign of the x86 default
    NaN in the host arithmetic, which would make it another host dependence
    of the golden model; that was not established. The class is not in the
    committed vector file.
14. The compiler emits an FP16 +Inf QUANT scale immediate for a degenerate
    tensor (maximum magnitude below about 0.0019).
15. Speculative-decode exactness does not hold on non-zero weights, and
    batch-16 programs run on uncalibrated fallback scales. Only the default
    (inert) configuration is gated.
16. Carried over unchanged from the plan as not covered: the two research
    perplexity gates (recorded as failing, not run), GPT-2 124M on RTL
    (opt-in), noncausal `SOFTMAX_FP32` (`0x1C`) and W4 hardware (product
    decisions, items 3 and 4 of the older list), the external QKT replay
    dataset, and formal proofs, gate-level simulation and physical sign-off.

Known limits of the new gates:

17. An unexplained Verilator 5.037 observation in `sfu_engine.sv`. With no
    `real_to_fp32_bits()` call left in state `F_G2_DQL`, the mode-0 (DPI
    reference) build returns +0 or -0 for every FP16 output: 531 of the 1391
    generated vectors pass. Building with `-fno-reorder` cures it. It
    reproduces on unmodified RTL with that loop removed. The helper functions
    are declared `automatic`, so shared static locals are ruled out. The
    cause is not established. The unreachable mode-0 branch is kept in that
    state because its presence avoids the effect.
18. `-DSFU_SYNTH_NO_DPI` on a build with an engine in mode 0 compiles that
    engine's datapath out, and the build still lints clean. Nothing in the
    RTL rejects the combination. Only a contract test on the Makefile
    (`test_verification_contracts.py`) keeps the define on exactly the builds
    with both engines in mode 1.
19. The helper engine still keeps raw FP16 scale registers, and its
    `fp16_mul_round_even` treats exponent 31 as a finite value. This is from
    reading the code; no test exercises it.
20. `test_ln_quality` replays its vectors on `test_sfu` and `test_sfu_synth`.
    The as-synthesized build is not part of the target; it passed the same
    512 vectors when its binary was run by hand at `584e33c`.
21. There is no committed test of an SFU operand range that leaves its
    buffer. An uncommitted probe showed 19 out-of-range programs faulting at
    dispatch with code 3 and 18 in-range programs running clean.
22. `verify-xinit` samples three seeds and all-ones per bench. The
    `run_program*` runners, the standalone benches and the `--vectors` and
    `--ln-vectors` modes are not in it.
23. The benches still read 18 internal signals that carry no
    `verilator public` annotation. Both supported versions expose them
    today; a later Verilator may not, as 5.055 did with the 18 that
    `24d7ab3` annotated.
24. Bug table: the `sync_clear_now` variant (`control_unit.sv:165`) is not
    in the table, and `sync_dma` is caught only through a fixture guard.
    These sub-checks pass on the RTL but have no injected bug behind them:
    the R-type and B-type rows of the decode matrix, CONFIG_ATTN reserved
    bits other than bit 32, max-abs lanes 0 to 6, `m_exact` values 5 and 15,
    and the SYNC mask `0b111` variant.
25. Coverage is a report without a threshold, and the benches listed under
    [Coverage baseline](#coverage-baseline-report-only) are outside it.

## October implementation

This section and the ones after it predate the December work. The October
text was written on 2026-10-13, and "current" in it means that date. Its
counts are superseded by
[the December section](#december-verification-hardening-2026-12-28). Its RTL
results were obtained on builds without `SFU_SYNTH_NO_DPI` (defect 2 above),
and its mandatory tiny co-simulation ran all-zero transformer weights.

The physical target is now a SKY130 hard macro with AXI pins, unchanged
448 KiB main SRAM and a 30 ns research objective; pads and packaging are
outside this scope. Expanded bank tests pass the exact buffer capacities and
next-rising-edge consumers. Independent capacity mappings verify 224 macros
and 63.877219 mm² of memory/periphery instance area, not die area. Live native
RSS/disk guards and serial execution now protect mapping. The small unplaced
timing diagnostic still violates SRAM input-slew limits, and pinned upstream
timing provenance is analytical rather than SPICE/PEX. SRAM timing and
full-core routing/extraction/DRC/LVS/power therefore remain open. The October 15
partial control/interconnect mapping passes with 30,432 physical standard
cells while explicitly excluding six compute/memory boundaries. Fresh macro
DRC reports one floating-metal-2 marker and has a documented SRAM rule-coverage
gap; it is not a pass. Parser A/B tests cover all 49 exact primitive parameter
sets, but the full SRAM transistor pilot has not yet completed. Fresh
connectivity extraction preserves all 125 top pins; unresolved input-purpose
omissions and a timed-out full LVS comparison prevent qualification. See the
[physical-gate status](physical_gate_status.md) for scope and evidence.

The [numerical-quality results](numerical_quality_results.md) supersede the
earlier finite-only quality characterization for the named active W8A16
window: compiled PPL 55.032995 versus original FP32 53.693769, a 2.494193%
increase within the user-selected 5% limit. All 256 live logit rows match the
corrected independent reference. The real LayerNorm reduction-order defect
is repaired and passes 1,026 exact native vectors across both modes; a fresh
real-row replay matches golden at zero ULP. The real-data GELU exponential
overflow is also repaired: both SFU modes pass 12 checks, and 8,526,144
primitive comparisons pass independent saturation/finite-output checks
(October 13 counts; the benches have grown since, see the December table). The
fixed first-block prefix has finite captures and respects the existing GELU
band. All 148 focused numerical/gate tests pass. The canonical software rerun
records HALT for every compiled step. The agreed bounded three-step hardware
gate passes, with exact logits/whole KV, two actual hardware-history links and
−3.930333% FP32-relative PPL on its matched prefix. Full 256-target RTL and
corpus-wide quality are not claimed.

On 2026-10-13 the required profile passed 537 tests with zero failures or
skips; 244 optional cases were deselected from the 781-node collection. All 32
affected prefill/generator/prefix-helper tests also passed. The strengthened
GELU gate was recorded with 18,522,288 exact valid-timing checks and 11,527
NaN-input checks; the first of these two figures did not reproduce in
December (18,523,722 at `94cc802`), and the bench's current totals are in the
December section.
The campaign below is the October 11–12 source epoch, not a blanket rerun of
all optional tests or performance measurements on these numerical changes.

See [the optimization results](optimization_results.md) for commands, current
test counts, corrected mode-1 cycle measurements, candidate acceptance, and
remaining gates. The September tables below are historical snapshots, not
fresh verification of the October changes.

Implemented candidates include real-row FC2 loading, exact QKV/FC2
quantization reuse with bounded lifetimes/fallback, indexed liveness, shared
prefill/decode data layout, data deduplication, and a one-beat instruction
buffer. They remain individually selectable through explicit compiler
options and separate buffered/unbuffered hardware runners. Hardware-target
IR validation rejects W4 and noncausal softmax before emission; the research
golden target preserves those software experiments.

Corrected DMA handling splits at 4 KiB and detects address overflow. A
directed concurrent SRAM/STORE regression additionally guards stalled AXI
write-data stability. Actual execution parameters and directional DMA,
instruction-fetch, and systolic-phase counters are recorded in JSON.

Obsolete Stage-5/embedding/KV tests and checkpoint metadata provenance were
repaired without relaxing numeric tolerances. The selected like-for-like
regression reference now models W8A16; legacy PPL comparisons still use W8A8
and remain failed. A 73-file executable-reference manifest and required
no-skip test profile now distinguish mandatory conformance from optional
large-model quality.

The final required profile passes 395 tests, plus eight affected prefill tests,
without failures or mandatory skips after short-context AV capacity and host
batch-priming corrections. Collection contains 639 nodes, with 244 optional
cases excluded from the required profile; this is not a final-source full-suite
pass. Reconciled evidence covers 637 distinct passing tests (395 required and
242 optional). All 54 formerly pending nodes execute without skips/timeouts;
their original 177-file epoch passes 51 and fails three. A test-only compatible
preset repair then passes all three affected checks, combining dependency-
unchanged evidence with fresh reruns rather than claiming one-source-hash
execution of all 639. Both legacy PPL failures remain unresolved.
The 124M finite-output metric records a
one-ULP first snapshot difference and 0/2 argmax agreement; its pass is not
a full-model accuracy or numerical-equivalence gate.
The optional default-preset 257-token comparison also fails its original
2% limit (95.699% difference); production calibration also fails (62.563%).
These compare compiled W8A16 with a retained
legacy W8A8 fake-quant policy, not matched RTL or the optimization preset;
these failed research gates and poor PPL results remain explicit.
Fresh native runners
pass the 128-check affected campaign. Four mode-1 core/wrapper hierarchy gates
resolve successfully, while their 27,891 raw-process diagnostics are not an
asserted structural proof. See the results report for identities and resources.

The final full GPT-2 campaign passes 14 shape executions/seven exact pairs
and 12 contiguous-sequence executions/six exact pairs. Stored FP16 logits
are finite and full KV matches. The sequence inputs demonstrably carry the
preceding RTL KV, rather than resetting history. The combined opt-in profile
reduces fixed-mix shape cycles by 7.264%, and three-step B1/B16 sequence cycles
by 12.181%/10.284%. These are matched cycle measurements, not trained-quality,
achieved-frequency or hardware-throughput claims.

Clean-source/fresh-build reproduction closes integration of those opt-in
changes: 395 required tests, eight affected prefill tests, 39 portable ASIC
static/mocked tests, eight tiny-model golden comparisons and four exact A/B
pairs pass. Both mode-1 runners are freshly compiled and match the performance
runner hashes; all 428 exported source hashes stay unchanged during the run.
Existing installed dependencies are reused, not freshly installed. This is
not an additional distinct-test count, full-model accuracy or physical signoff.
Source, binaries, logs and payload evidence are retained under
`build/optimization-20261011/clean-source-final/`. Compiler defaults and wrapper
fetch defaults remain unchanged.

The SKY130 macro-bank prototype is deliberately isolated: a delayed-write
overlay passes 96,804 equivalence cycles, including the inferred old-data
Port B collision contract. Macro timing is not yet validated. Real-memory
chip binding, IO, full-chip PNR, DRC/LVS and
power remain unresolved. SKY130/ICSprout55 leaf reports must not be scaled
into full-chip area, achieved frequency or energy/token.

## What works

### Software

- Fixed-width ISA encoding, validation, assembly, disassembly, relocation, and
  runtime patch sites.
- nanoGPT/GPT-2 and DeiT graph frontends.
- W8A16 code generation with tiled large weights, packed attention, INT8 KV
  cache, dynamic activation scaling, and folded bias epilogues.
- Relocatable `ProgramBundle` images with prefill and decode streams.
- Golden execution through `Simulator` and serving through `HostRunner`.
- Batched decode at B=1, B=16, and B=32; chunked multi-token prefill; optional
  prompt-lookup speculative decoding.
- PTQ research paths for W8 and W4, including QuaRot, AWQ, GPTQ, SmoothQuant,
  Hessian-guided calibration, and TurboQuant-KV.

### RTL

- In-order fetch/decode/control with architectural faults.
- 16×16 chained INT8 systolic array and INT32 accumulation.
- Burst DMA plus transposed INT8 LOAD.
- Blocking retained helper instructions.
- Generation-2 W8A16 SFU with pipelined divide, square root, exponential,
  GELU, dequantization, LayerNorm finalization, and MAX_ABS scale generation.
- ABUF/WBUF/ACCUM SRAM subsystem with separate systolic write Port S and
  collision faults.
- Native Verilator unit, subsystem, primitive, and program-level benches.
- Full shared-core generic Yosys hierarchy/check/stat gate, and SKY130 and
  FPGA wrapper elaboration checks. Both passed in CI on 2026-12-28, after
  `584e33c` changed the SFU ([First CI run](#first-ci-run)).
- Since 2026-12-28: a simulation-only assertion checker on every `taccel_top`
  bench, generated MATMUL and SFU vector gates, standalone benches for every
  FP32 primitive on the chip path, as-synthesized simulation of the mode-1
  runners, and report-only coverage and reset-randomization targets.

## Current ISA boundary

The instruction word is 64-bit big-endian with a 5-bit opcode.

- Six generation-1 SFU opcodes (`0x0E`, `0x0F`, `0x10`, `0x12`, `0x15`,
  `0x16`) are retired. Names remain only for diagnostics; the assembler,
  executable decoder, golden simulator, and RTL do not run them.
- Retained helper opcodes (`REQUANT`, `SCALE_MUL`, `VADD`, `REQUANT_PC`,
  `DEQUANT_ADD`) remain legal in RTL.
- The causal generation-2 path uses `MASKED_SOFTMAX_FP32` (`0x1D`).
- `SOFTMAX_FP32` (`0x1C`) is represented and executable in Python but is
  deliberately illegal in RTL because no supported causal frontend consumes
  it. This software/RTL asymmetry is unresolved.
- `CONFIG_TILE.weight_int4` is implemented by Python encoding, packing, and
  golden execution. RTL does not decode bit 28, so W4 is not a hardware mode.

See [the ISA specification](../software/docs/isa_spec.md) for the complete
opcode and field matrix.

## Historical September verification snapshot

The September cleanup established this post-refactor baseline:

| Gate | Result |
|---|---|
| Python module compilation | Pass |
| Complete Python test collection | 462 tests collected |
| Focused ISA/golden/W8A16 tests | 144 passed |
| Assembler, bundle, and RTL-golden tests | 43 passed, 1 optional 124M test skipped |
| Active quantizer twin | 27 passed |
| Native decode/control/SFU/chained/QKT checks | 94 passed |
| QKT replay/padded cases | 17 skipped without external replay data |
| Generation-2 fixture regeneration | 10 cases; zero raw payload drift |
| Golden simulator freeze hash | `cc1bc64f34bf7b5a53a5760bcd500dca10cb8080` |
| Full-design generic Yosys elaboration gate | Pass; 83.24 s, 1.93 GB peak, 54,998 hierarchy cells |

The last broad Python execution before cleanup collected 493 tests and exposed
pre-existing fixture, embedding, and W4 failures plus one very long test. The
cleanup removed retired tests, producing the then-current 462-test collection; all
surfaces changed by the cleanup were rerun and passed. A new broad execution
should be compared with that baseline rather than assumed to be zero-failure.

The 2026-09-03 documentation reconciliation rechecked collection, Python
compilation, ISA/assembler behavior, and the golden pin. The 71 selected
ISA/assembler/pin tests passed. A combined run that also included the Stage-5
preset module produced 80 passes and four existing failures. Those tests
monkeypatch the old `taccel.runtime.calibration` symbol after the implementation moved to
`calibration.output_aware`, so the real evaluator sees intentionally incomplete
fixtures and raises `KeyError: n_embd`. This was a test-maintenance issue,
not a documentation regression; the October contract repairs address it.

## Historical performance evidence

Direct measurements after the July pipeline campaign (not the corrected
October both-datapaths-mode-1 baseline):

| Shape | Context position | Step cycles | Cycles/token | ACCUM diagnostic SHA-1 prefix |
|---|---:|---:|---:|---|
| B=1 | 511 | 18,318,261 | 18,318,261 | `eeab004014642d14` |
| B=16 | 510 | 49,998,042 | 3,124,878 | `205682b6515f7e85` |

Conditions:

- GPT-2 124M frozen performance bundle.
- Historical `run_program_synth` selected the synthesizable SFU; helper-mode
  build provenance was not verified. The old target omitted that override.
- `--fast-beats`, one 128-bit DRAM beat per core cycle.
- Measurements include pipeline changes through `451e7df`.

The older 34.41 MHz post-PNR number was produced before all later long paths
were integrated into the measured SFU. It is useful only as a historical
conversion point. Applying it illustratively gives about 1.879 tok/s for B=1
and 11.012 aggregate tok/s for B=16, but those are not current full-chip
sign-off numbers.

Historical timing evidence is a set of standalone or partial-lane measurements:
known long combinational paths were reduced to roughly one FP primitive per
stage, generally in the 27–32 ns range depending on mapping context. The final
whole-lane post-`451e7df` placement rerun exceeded the available 15 GB memory.
Full-SFU/full-chip PNR on a larger machine remains necessary.

## Physical implementation status

### ASIC

- SKY130 wrapper, behavioral SRAM macro boundary, Yosys scripts, OpenSTA
  drivers, and direct OpenROAD block scripts exist.
- Per-block and primitive measurements exist.
- SRAM macro banking, real IO integration, full-chip placement/routing,
  DRC/LVS, and a tape-out target are unresolved.

### FPGA

- The shared core and FPGA wrapper elaborate through `sv2v + yosys` (last
  run in CI on 2026-12-28, after `584e33c`).
- Clock, reset, DDR, and IO blocks are placeholders.
- No device, board, vendor project, or constraints file is selected.

## September cleanup

Commit `3486c01` removed 7,747 lines and added 155 across 60 files:

- Removed the dormant Cocotb tier.
- Removed the obsolete control-only synthesis gate and black-box stubs.
- Removed generation-1 SFU instruction classes, assembly syntax, golden
  implementation, compiler code, and tests.
- Removed the invalid QKT-history test and its history-only helpers.
- Removed dead SFU/compiler helpers and stale imports.
- Updated current build files, fixture provenance, tests, and ISA diagnostics.

Retired numeric opcode constants remain so old binaries fail with a clear
diagnostic rather than changing the numeric allocation.

## Open decisions and work

This is the October list. The items opened by the December verification work
are under [Open items and decisions](#open-items-and-decisions).

1. Run full-SFU/full-chip physical timing on a machine with sufficient memory.
2. Select and integrate ASIC SRAM macros and IO cells, or select an FPGA board
   and replace the platform stubs.
3. Decide whether to add noncausal softmax hardware; current hardware-target
   compilation already rejects it, while research-golden remains explicit.
4. Decide whether to add W4 hardware; hardware-target compilation already
   rejects it, while research-golden retains INT4 experiments.
5. Resolve the two retained legacy PPL failures and the characterized 124M
   RTL/golden numerical gap before promoting trained-model quality; all 639
   collected Python nodes already have an explicit disposition.
6. Re-measure end-to-end fmax and throughput before publishing a new headline.
