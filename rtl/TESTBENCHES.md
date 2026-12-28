# RTL testbench guide

**Updated:** 2026-12-28 for the entry points, the as-synthesized builds, the
assertion checker, the generated vector gates, the primitive benches,
coverage and the bug-injection probe, as of commit `584e33c`. Paragraphs that
carry an October date describe that date. Measured counts are kept in one
place, [the project status](../docs/project_status.md#measured-results).

Native Verilator C++ benches are the supported RTL verification framework.
The former Cocotb tier was dormant, superseded, and removed in `3486c01`.
Icarus is best-effort only.

## Entry points

```sh
make -C rtl/verilator verify          # verify-rtl, then verify-cosim
make -C rtl/verilator verify-rtl      # every native bench in the Makefile
make -C rtl/verilator verify-cosim    # mode-1 runner + required pytest profile
```

- `verify-rtl` runs every target in `VERIFY_RTL_TARGETS` and ends with
  `=== verify-rtl: every native bench passed ===`. It needs Verilator, a C++
  compiler and, for the three vector generators (`gen_ln_vectors.py`,
  `gen_matmul_vectors.py`, `gen_sfu_vectors.py`), a Python with NumPy. The
  generators find the golden model under `software/` themselves.
- `verify-cosim` builds `run_program_synth`, generates the tiny fixture if it
  is missing, validates it against its tracked pin, and runs
  `pytest software/tests --verification-profile required`. It ends with
  `=== verify-cosim: required software/co-sim profile passed ===`.
- `verify` is both. `all` is the older six-bench subset described below; it
  is not a substitute.

Options:

| Variable | Default | Meaning |
|---|---|---|
| `PYTHON` | `../../.venv/bin/python` | Interpreter for the generators and pytest. A path is resolved from `rtl/verilator`, not from where `make -C` was typed: pass an absolute path or a bare command name. |
| `VERILATOR` | `verilator` | Verilator executable. |
| `SVA` | `1` | Compile the assertion checker into every `taccel_top` bench (see [Assertion checker](#assertion-checker)). |
| `REQUIRE_QKT_REPLAY` | `0` | `1` turns a skipped QKT replay or padded bench into a failure. |
| `SFU_VECTORS_SOFTMAX_MODE` | `ceiling=1` | How `test_sfu_vectors` compares masked-softmax tiles (see [SFU](#sfu)). |

Tool versions: Verilator 5.037 and 5.055 are the two versions the benches
have been built and run with, and CI pins 5.055 (oss-cad-suite 2026-11-23).
What was run on which version is in
[the project status](../docs/project_status.md#verilator-versions).
A failed assertion ends a bench through SIGABRT (status 134) on 5.037 and
with status 1 on 5.055.

Parallel builds: `make -jN` builds and runs N benches at a time. Inside one
bench the C++ compile is serial, because `verilator --build` does not inherit
make's job server ("jobserver unavailable: using -j1" in the log). Use
`-Otarget` with `-j` to keep each bench's output together, and `-k` to see
every failing bench in one run.

Skips are never passes:

- A QKT replay or padded binary whose cases were all skipped (no
  `RTL_QKT_REPLAY_DIR`) exits 77. The Makefile prints
  `SKIPPED (not a pass): ...` and continues; with `REQUIRE_QKT_REPLAY=1` it
  fails instead. `verify-rtl` therefore passes without the external dataset,
  and its closing line does not mean those cases ran.
- The required pytest profile turns a skipped mandatory test into a failure.
  A missing `run_program_synth` binary is such a skip, which is why
  `verify-cosim` builds it first.
- `coverage` lists a bench that exits 77 as SKIPPED and fails on a bench that
  produced no data.

## Build modes

| Mode | Target/example | SFU / helper mode | `SFU_SYNTH_NO_DPI` | Meaning |
|---|---|---|---|---|
| Reference | `test_sfu`, `test_helpers`, `run_program` | 0 / 0 | no | DPI-backed behavioral SFU/helper comparison path |
| Mixed units | `test_sfu_synth` | 1 / 0 | no | Mode-1 SFU next to the reference helper |
| Mixed units | `test_helpers_synth` | 0 / 1 | no | Mode-1 helper next to the reference SFU |
| As-synthesized units | `test_sfu_helper_synth` | 1 / 1 | yes | The SFU bench on the design synthesis elaborates |
| As-synthesized program | `run_program_synth` | 1 / 1 | yes | Instruction buffer enabled; the mandatory co-simulation runner |
| As-synthesized program baseline | `run_program_synth_nofetch` | 1 / 1 | yes | Instruction buffer disabled |
| As-synthesized, no overlap | `run_program_noovl` | 1 / 1 | yes | `SYS_DMA_OVERLAP=0` serialization reference |

"As-synthesized" means built the way the synthesis flows build the design.
The ASIC, FPGA and `synth-check` flows always elaborate with
`-DSFU_SYNTH_NO_DPI` and both mode parameters at 1. The define removes every
`` `ifndef SFU_SYNTH_NO_DPI `` region: the DPI imports and the `real`-typed
reference code. Until `584e33c` no Verilator build defined it, so every
"mode-1" simulation still compiled those regions, and two of them were on the
mode-1 path. The simulated design passed while the synthesized one
dequantized zeros (see
[the project status](../docs/project_status.md#defects-found-and-fixed)).

The Makefile variable `NODPI_BUILDS` lists the builds that get the define:
the four with both engines in mode 1. Do not add a mixed or mode-0 build to
it. The define compiles a mode-0 engine's datapath out without an error or a
warning, and nothing in the RTL rejects that combination;
`software/tests/test_verification_contracts.py` checks that exactly these four
builds carry the define and that the synthesis flows still set it. The
`coverage` and `verify-xinit` rebuilds inherit the flag and report
`FLAG_FAIL` if a rebuilt bench has it when it should not, or the reverse.

The three hardware program variants use 1 GiB modeled DRAM by default
(`DRAM_SIZE_124M`) so GPT-2 124M bundles fit. `run_program_noovl` also enables
the instruction buffer. Inspect the runner JSON `configuration` fields
`sfu_synth_mode`, `helper_synth_mode`, and `fetch_buffer_enabled`; a binary's
directory name is not evidence of its datapath configuration. Historical
SFU=1/helper=0 measurements are not the corrected hardware baseline.

The Makefile tracks both shared C++ headers and included `.svh` files as
prerequisites. If a source/header changes, do not bypass Make's rebuild check
by executing an old binary directly. Python conformance and benchmark helpers
also reject runners older than relevant RTL/C++/header/filelist/Makefile inputs.

## Main aggregate

```sh
make -C rtl/verilator all
```

This runs exactly:

- `test_decode`;
- `test_control`;
- `test_dma`;
- `test_helpers`;
- `test_sfu`;
- `test_systolic`.

Both engines are in reference (DPI) mode in all six. `all` omits:

- every build with a mode-1 datapath: `test_sfu_synth`, `test_helpers_synth`
  and the as-synthesized `test_sfu_helper_synth`;
- `test_ln_quality`, `test_sfu_vectors` and `test_systolic_vectors` (the
  generated vector gates);
- the buffered configurations `test_dma_buffer` and `test_fetch_buffer`, and
  `test_fetch_no_buffer`;
- `test_addr_raw_hazard`, the chained systolic benches,
  `test_accum_snapshot_readback`, `test_systolic_query` and the QKT benches;
- `test_sva_scenarios`;
- every standalone FP32 primitive bench;
- the program runners and everything under `verify-cosim`.

`verify-rtl` is `all` plus all of the above except the last item. A new bench
target must be added to `VERIFY_RTL_TARGETS`, or no aggregate runs it.

## Focused benches

### Frontend and control

```sh
make -C rtl/verilator test_decode
make -C rtl/verilator test_control
make -C rtl/verilator test_addr_raw_hazard
make -C rtl/verilator test_fetch_no_buffer test_fetch_buffer
```

`test_decode` includes illegal checks for the six retired generation-1 SFU
opcodes and RTL-reserved `SOFTMAX_FP32` `0x1C`, and since `a3252ca` a
reserved-encoding matrix of 252 checks. `test_control` covers issue, SYNC
(including that SYNC waits for the SFU), configuration, dispatch, and
architectural faults. It checks that the six retired opcodes and `0x1C` fault
with `FAULT_ILLEGAL_OP`, with legal and with reserved buffer IDs.
`test_addr_raw_hazard` also covers SET_ADDR_HI followed by SET_ADDR_LO.

The focused fetch bench exercises both instruction-buffer configurations,
including the protocol, coherence and fault contracts. Full-core STORE-to-
instruction coherence is also covered by `test_dma_buffer`. On 2026-10-11,
both focused fetch configurations passed all seven cases, including stalled
request stability, invalidation during an outstanding refill, same-cycle
invalidation/response, response errors and sticky fault reset.

### DMA and helpers

```sh
make -C rtl/verilator test_dma
make -C rtl/verilator test_dma_buffer
make -C rtl/verilator test_helpers
make -C rtl/verilator test_helpers_synth
make -C rtl/verilator test_sfu_helper_synth
```

The DMA bench covers regular transfer, errors, transposed LOAD, 4 KiB page
boundaries under backpressure, effective-address overflow, split-transfer
response errors and instruction coherence. `test_dma_buffer` reruns it with
the instruction buffer enabled. The helper mode-1 bench exercises the
synthesizable helper datapath rather than only the DPI reference;
`test_sfu_helper_synth` runs SFU cases with both mode bits set to 1.

On 2026-10-11, `test_dma` and `test_dma_buffer` each passed **35/35** checks
(historical; current counts are in the project status). The additions since
then:

- 12 cases (4 collision shapes in 3 variants) that drive a DMA Port-A access
  and a systolic Port-S access to one buffer in one cycle, prove that the
  overlap occurred, and require fault code 3 (`28d1d74`);
- 12 cases for HALT with a STORE, LOAD, MATMUL or SFU operation still in
  flight, a DMA fault and a collision at HALT, and pins of the idle-engine
  HALT timing (`0199214`).

The 16 page-boundary shapes use full-address-mixed data and exact accepted
AR/AW address-and-length sequences, distinguishing transpose stripes and
successive pages rather than relying on repeating byte patterns.

The fetch-counter regression holds and reasserts `start` while a program is
busy, compares every accepted instruction AR with the observed counter, and
checks ignored post-HALT starts plus a reset-qualified new run. It fails before
the accepted-start guard and passes in both fetch configurations afterward.

The stalled-STORE regression issues a legal systolic Port-S read from a
different row of the same ABUF while DMA `WVALID` is backpressured. It failed
before the payload-hold fix in both fetch configurations because SRAM output
changes leaked onto stalled `WDATA`; after the fix, it checks stable AXI data,
the stored bytes and all concurrent MATMUL results. Its unstalled control
retains the pre-fix 45-cycle total without buffering and 42-cycle total with
buffering, with the first write beat two cycles after AW and subsequent beats
every two cycles, including a page split. These are directed bench timings,
not full-model throughput measurements.

### SFU

```sh
make -C rtl/verilator test_sfu
make -C rtl/verilator test_sfu_synth
make -C rtl/verilator test_sfu_helper_synth
make -C rtl/verilator test_sfu_vectors
```

One bench source, `test_sfu.cpp`, is built three ways. `test_sfu` is the DPI
reference. `test_sfu_synth` has the mode-1 SFU next to the reference helper
and is built without `SFU_SYNTH_NO_DPI`; this guide used to call it the
generation-2 chip-path gate, which it is not. The build that matches what
synthesis elaborates is `test_sfu_helper_synth` (see
[Build modes](#build-modes)).

The bench runs ten frozen fixture vectors, a scale-write/consumer-chain test,
and a 32-element signed GELU-tail regression, covering dequant, scaled
dequant, VADD, LayerNorm, GELU, masked softmax, quantization, and MAX_ABS
scale generation. On 2026-10-13, both `test_sfu` and `test_sfu_synth` passed
**12/12** checks (historical). The tail case includes the captured input
10.8671875 and independently expects the positive saturated result to equal
the input and the negative result to be negative zero. Directed cases added
in `a3252ca` place the MAX_ABS maximum in every lane and check `m_exact` row
counts.

`test_sfu_vectors` replays generated vectors for every legal generation-2
SFU opcode (`0x17` to `0x1F` without `0x1C`). `gen_sfu_vectors.py` drives the
frozen golden simulator to produce multi-shape cases, and each of the three
builds replays every case and compares every output element, the guard rows
around the destination, and all 16 scale registers. All three builds always
run; a failure in any fails the target, and no class of cases can be opted
out. Exact operations are compared bit for bit. GELU is held to its 3-ULP
band and prints its FP16-ULP distribution.

Masked softmax is the one operation with an option. Its frozen 0-ULP policy
was established on one fixture; on the generated tiles RTL and golden differ
by 1 FP16 ULP on a few visible elements (an open finding, see
[the project status](../docs/project_status.md#open-items-and-decisions)).
`SFU_VECTORS_SOFTMAX_MODE` selects how the visible-key elements are compared:

| Value | Behavior |
|---|---|
| `ceiling=N` | Fail a tile that has an element more than N ULP from golden. The default is `ceiling=1`. |
| `report` | Print the ULP distances per tile and never fail on them. |

The default `ceiling=1` is a regression ratchet set at the measured maximum:
it fails if the distance grows. It is not an accuracy band, it does not say
1 ULP is acceptable, and it changes no frozen band. `ceiling=0` fails on the
known elements. In every mode masked positions, tiles whose keys are all
equal, non-finite encodings, signed zeros and the guard rows are compared
bit-exactly, and each build prints one `SOFTMAX SUMMARY` line with the element
count at each ULP distance. A binary run by hand with `--vectors` and no
`--softmax-mode` uses `report`; the Makefile always passes the variable.

The separate LayerNorm quality gate runs both SFU modes:

```sh
make -C rtl/verilator test_ln_quality
# Optionally include a retained real GPT-2 row:
make -C rtl/verilator test_ln_quality \
  LN_CAPTURED_PREFIX=/absolute/path/to/first-ln-001
```

`rtl/verilator/gen_ln_vectors.py` generates 512 deterministic cases: eight
patterns at every legal width from 16 through 1024 in steps of 16. The patterns
cover normal, near-constant, cancellation, wide-range, extrema, positive-zero,
negative-zero and subnormal inputs. Expected values use the frozen simulator's
NumPy FP32 mean/variance expression, not a copy of the RTL reduction traversal.
The gate compares raw FP16 output bytes, including signed zero. Generated
vectors live in ignored `rtl/verilator/build/ln_quality.bin`; the existing
73-entry frozen reference manifest and its fixtures are not regenerated.

`LN_CAPTURED_PREFIX` adds a 768-element real `block0_ln1` case only after
checking its four array hashes and reproducing its expected output with the
unchanged NumPy expression. With that case included, both SFU modes passed
**513/513** vectors on 2026-10-13. This validates the repaired pairwise mean
and variance reduction order at the existing zero-ULP LayerNorm contract;
it does not establish full-model numerical quality. `test_ln_quality` is not
part of `make all`; it is part of `verify-rtl`. It replays the vectors on
`test_sfu` and `test_sfu_synth` only. The as-synthesized build is not in the
target; its binary takes the same file with
`build/test_sfu_helper_synth/Vtaccel_top --ln-vectors build/ln_quality.bin`.

### Systolic

```sh
make -C rtl/verilator test_systolic
make -C rtl/verilator test_systolic_array_chained
make -C rtl/verilator test_systolic_chained
make -C rtl/verilator test_accum_snapshot_readback
make -C rtl/verilator test_systolic_query
make -C rtl/verilator test_systolic_qkt
make -C rtl/verilator test_systolic_vectors
```

`test_systolic_qkt` aggregates:

- `test_systolic_qkt_basic`;
- `test_systolic_qkt_replay`;
- `test_systolic_qkt_padded`.

Replay and padded cases require `RTL_QKT_REPLAY_DIR`, an external captured
dataset that is not in the repository. Without it each of the two binaries
runs no case and exits 77; the Makefile prints `SKIPPED (not a pass)` and the
aggregate continues. Set `REQUIRE_QKT_REPLAY=1` where the dataset is supposed
to be present, so that a missing dataset fails. Before `435e6ab` these
binaries printed "0 / 0 tests passed" and exited 0. The obsolete history
bench was removed because it emitted a retired opcode and every case skipped.

`test_systolic_vectors` is a generated MATMUL sweep over the legal shape
range and every buffer placement the RTL executes. `gen_matmul_vectors.py`
checks its NumPy integer oracle against the golden simulator for every case;
the chained top-level bench (the `test_systolic_chained` binary, run with
`--vectors`) then replays the file and compares every INT32 result element
and the untouched rest of all three SRAMs. `test_systolic` also checks a
back-to-back MATMUL issued without a SYNC (`a3252ca`).

The main systolic bench also checks phase accounting: load, data, K-boundary,
flush, drain and other cycles must partition systolic busy time, while compute
steps equal data plus flush cycles.

### FP32 primitives

```sh
make -C rtl/verilator \
  test_fp32_add \
  test_fp32_div test_fp32_div_p3 test_fp32_div_p4 \
  test_fp32_div_p5 test_fp32_div_p6 \
  test_fp32_sqrt test_fp32_sqrt_p3 test_fp32_sqrt_p4 test_fp32_sqrt_p6 \
  test_fp32_exp_p18 test_fp32_gelu_p33 \
  test_fp32_mul test_fp16_to_fp32 test_fp32_to_fp16 \
  test_i32_to_fp32 test_fp32_quantize_i8
```

Pipelined primitive gates compare against their combinational parent or DPI
reference according to the individual bench contract. `fp32_exp_p18` and
`fp32_gelu_p33` are not experimental standalones: both are integrated into the
current SFU datapath.

The last five targets (`1564091`) cover the chip-path primitives that had no
bench of their own. Each links only its own module and compares it bit for
bit against an independent host oracle:

| Target | Oracle and stimulus |
|---|---|
| `test_fp32_mul` | Host IEEE-754 float multiply. Special-value cross matrix, constructed exact rounding ties (normal and subnormal results, both directions), overflow and underflow boundaries, random pairs. |
| `test_fp16_to_fp32` | Exhaustive over all 65,536 inputs, against a conversion written from the binary16 value definition and cross-checked against the compiler's `_Float16` where available. |
| `test_fp32_to_fp16` | Nearest-representable-value reference with ties to even, built from the binary16 value table. Every FP16 value and every FP16 rounding midpoint with their neighbouring FP32 values, overflow and underflow boundaries, random. |
| `test_i32_to_fp32` | Host `(float)int32_t`. Every power of two and its neighbours, a window around every rounding boundary from 2^24 to 2^31, constructed ties in both directions, random including log-uniform magnitudes. |
| `test_fp32_quantize_i8` | Host `nearbyintf` (ties to even), clamp to [-128, 127], NaN to 0. Every half-integer and integer around the int8 range with neighbours, specials, random. |

Since `0ac7c73` the exp and GELU benches have a second, independent check.
Comparing a pipeline only against its combinational parent passes a defect
that both share, such as a wrong coefficient. Both benches now also compare
against a host binary64 reference (`exp()`; the tanh GELU formula) and
require the error to stay inside an envelope that was measured on this RTL
and then frozen in the bench source:

- `test_fp32_exp_p18`: normal results within 3.019 FP32 ULP and 2.544e-07
  relative; results below 2^-126 within 2.000 x 2^-149.
- `test_fp32_gelu_p33`: one bound per input band in FP32 ULP, and at most one
  FP16 code of distance over all 63,488 finite FP16 inputs.

The envelopes are regression bounds, not ISA bands: they change no frozen
band and state what this implementation does, not what a specification
requires. Stimulus is deterministic (raw `std::mt19937` words and exact
arithmetic), and both benches fail with `FAIL: check counts are off` if a
total differs from the value in the source, so a bench cannot pass having
lost a phase.

The GELU gate also checks mathematical properties independently of the
combinational implementation: positive saturated-tail outputs equal their
inputs, and tested finite inputs produce finite outputs. Directed coverage
includes every positive finite FP16 value at least 10 and its negative partner
(26,112 inputs), the captured 10.8671875 failure, and valid bubbles. These
checks catch a defect shared by the combinational and pipelined implementations,
such as the former `Inf/Inf` in the exponential ratio. The repair handles the
positive-infinite exponential's limiting ratio before division; it does not
mask arbitrary NaNs or relax the GELU tolerance.

Historical, 2026-10-13: `test_fp32_gelu_p33` was recorded with **8,526,144**
bit-exact comparisons and zero failures, including **2,285,857** independent
positive-tail checks and **8,514,615** finite-input checks, plus
**18,522,288** exact 33-stage valid checks and **11,527** independent
NaN-input checks. Its supervised run took 47.321 s and peaked at 104.453 MiB
sampled test-process-group RSS. These overlapping checks are not separate
test cases. These are not the bench's current totals, and two of the five
(2,285,857 and 18,522,288) did not reproduce on the December host even
before the bench changed; the current totals and that comparison are in
[the project status](../docs/project_status.md#measured-results).
The strengthened gate's log and resource record are under
`build/optimization-numerical-20261013/supervision-gelu-timing-final-v1/`.
The earlier native SFU, LayerNorm and GELU results remain retained in
`build/optimization-numerical-20261013/supervision-native-final-v1/run.log`.

All 12 standalone FP32 suites that existed then subsequently passed in a
serial run on 2026-10-13, taking 85.363 s supervised wall time and peaking at
19.438 MiB sampled process-group RSS. The log and resource record are under
`build/optimization-numerical-20261013/supervision-all-primitives-final-v1/`.

### Assertion checker

```sh
make -C rtl/verilator test_sva_scenarios
make -C rtl/verilator test_control SVA=0 BUILD_DIR=build_nosva
```

`rtl/common/src/assertions/taccel_sva.sv` is a simulation-only checker that
is attached to `taccel_top` with `bind`. It is not in `core.f` and is never
passed to `sv2v` or Yosys. With the default `SVA=1` every rule that verilates
`taccel_top` compiles it and enables it with `--assert`, in the bench's
normal build directory, so every `taccel_top` bench and the program runners
check it on every run. It holds 57 assertions at `584e33c`, one of them the
self-test canary: AXI payload stability, the 4 KiB boundary, WLAST, reads and
writes inside the validated DMA window; SRAM port exclusivity and
out-of-range access implies fault; sticky `done`/`fault`, no dispatch after a
fault, HALT only with every engine idle; the systolic engine writes only
ACCUM and never takes `src1` from ACCUM.

A failed assertion prints
`%Error: ... Assertion failed in TOP.taccel_top.u_taccel_sva.<name>: ...` on
stdout and stops the simulation with a non-zero status. The co-simulation
tools print the tail of the runner's stdout for that reason.

`SVA=0` builds without the checker and without `--assert`. Use it only with a
private `BUILD_DIR`: make cannot see that an existing binary was built with
the other setting. `coverage` uses it to measure the design alone.

`test_sva_scenarios` drives the assertion antecedents that the other benches
do not reach: AXI backpressure without a C++ protocol checker in front, extra
clocks after `done`/`fault`, a second instruction behind a busy STORE,
out-of-range systolic drain, same-buffer Port A / Port S use, every MATMUL
buffer placement, and transposed-LOAD lengths below, at and above a stripe.
The assertions are the checkers; the bench itself expects only "halts
cleanly" or "faults with code N". Its last step is a canary: the bench is
built with `+define+TACCEL_SVA_SELFTEST`, and with `+sva_selftest` the run
must stop on `a_selftest_canary`. The target fails if it does not, which is
what a build without active assertions would look like. This bench is always
built with the checker; `SVA=0` does not apply to it.

## Program-level conformance

Build the mandatory hardware runner and, for matched fetch comparisons, the
corrected no-buffer baseline:

```sh
make -C rtl/verilator run_program_synth run_program_synth_nofetch
```

Prepare the deterministic tiny fixture and run the mandatory software/RTL
core. `make -C rtl/verilator verify-cosim` does exactly this, after building
`run_program_synth`:

```sh
test -f software/tests/fixtures/generated/nanogpt_shakespeare_char_d128_l2.pt || \
  PYTHONPATH=software .venv/bin/python software/tools/train_tiny_fixture.py
PYTHONPATH=software .venv/bin/python software/tools/train_tiny_fixture.py --validate-only
PYTHONPATH=software .venv/bin/python -m pytest -q software/tests --verification-profile required
```

Fixture pins. The checkpoint (`*.pt`) is generated and ignored by git; its
metadata (`*.pt.json`) is tracked and is the pin. Since `c9b22a7` the
metadata of the generated fixtures holds portable content only: a
repository-relative path and `provenance.payload_sha256`, a hash of the
state-dict tensors and the config. It no longer holds the `torch.save` file
hash, the torch version or an absolute path, so generating the fixture does
not modify a tracked file.
`--validate-only` loads the checkpoint and compares its payload hash with the
pin. The generator never replaces an existing pin implicitly: if a fresh
generation differs from the tracked metadata it writes nothing and fails.
`--repin` replaces the metadata deliberately; for a tracked file that changes
the pin for everyone, so report both hashes with the torch version and
platform before doing it. The payload pins have been reproduced on one host
only.

The required profile selects core modules, excludes optional 124M cases and
turns a skipped mandatory test into a failure. Tests that launch the
hardware runner carry the `rtl` marker, which `conftest.py` enforces in both
directions from the launches it observes; `pytest -m rtl` selects them.

The default tiny fixture has all-zero attention and MLP weights, so the legs
that use it compare zeros in every QK^T, MLP and GELU node. Since `c9b22a7`
the required profile also runs the co-simulation on seeded random weights
(scales 0.02 and 0.2), on a d128 model trained inside the test session, and
on batched decode and dense prefill at scale 0.2, and it first checks that
the compared golden activations are not zeros. See
[the project status](../docs/project_status.md#zero-weight-history-of-the-mandatory-co-simulation).

Historical, 2026-10-13: the required profile passed
**537 tests** with zero failures or skips; 244 optional cases were deselected
from a 781-test collection (the current count is in the project status). The
supervised run took 93.831 s and peaked at
689.094 MiB sampled test-process-group RSS. Its log and resource record are
under `build/optimization-numerical-20261013/supervision-required-final-v1/`,
with exact test outcomes in
`build/optimization-numerical-20261013/required-final.xml`. This required-profile
pass does not rerun or resolve the historical optional PPL failures below.

The separate affected run passed 32 tests (eight prefill, six LayerNorm-vector
generator and 18 diagnostic-helper tests) plus five subtests in 13.381 s
supervised wall time, peaking at 300.969 MiB sampled process-group RSS. Its
log/resource record and JUnit outcomes are retained in
`build/optimization-numerical-20261013/supervision-affected-final-v1/` and
`build/optimization-numerical-20261013/affected-final.xml`. These results are
reported separately, not added to the 781-test software collection.

### Historical October 11 and 12 validation

The following suite and clean-source counts predate the October 13 numerical
repairs. They describe retained historical evidence, not a fresh full-suite
run of the current RTL and software.

On 2026-10-11 the required profile passed 395
tests with zero skips or failures; 244 optional cases were deselected from a
639-test collection. All eight affected multi-token prefill tests and both
offline Hugging Face converter-parity tests also passed after the AV-residency,
stored-row mapping and host lockstep-priming fixes.

On 2026-10-12, all 180 optional tests with only earlier-source evidence passed
a rerun against the same 177 Python source-file hashes, with no failures or
skips. The rerun took 230.981 s wall time and peaked at 830.56 MiB sampled
test-process-group RSS. That rerun established 585 distinct current-source
passes: 395 required and 190 optional. Its exact IDs, logs and source/resource
records are retained locally under
`build/optimization-20261011/python-final/earlier-current-180/`.

The separately bounded 124M RTL finite-output characterization passed on
2026-10-12 in 702.241 s
wall time, with 2850.5 MiB peak sampled test-process-group RSS and source
hashes verified at completion. The regular optional phase passed 46/48 tests
and the slow phase passed 4/5, with no skips or incomplete outcomes. The original
639-test epoch therefore ended at 636 passes and three failures, with all 177
Python source-file hashes unchanged. Its ledger, logs and identity manifest
remain unchanged under `build/optimization-20261011/python-final/final-optional/`.

Only `software/tests/test_run_gpt2.py` subsequently changed: its CLI fixtures now
select compatible explicit `--ptq-preset` arguments, with assertions and
numerical tolerances unchanged. Both module tests and its verification-contract
importer passed a fresh three-test run in 45.49 s pytest time (47.195 s supervised
wall time, 2753.844 MiB peak sampled test-process-group RSS). The reconciled
result is 637/639 passes: 395 required and 242 optional, consisting of 634
dependency-validated carried passes and three fresh passes. All 639 tests were
not rerun under one source hash. The new ledger and retention manifest are under
`build/optimization-20261011/python-final/test-contract-repair/`.

Both research PPL gates remain failed: relative golden/fake-quant PPL differences
were 95.6993% for the regular gate and 62.5625% for production calibration,
against the unchanged 2% limit. This is not a whole-suite or language-quality
pass, and the original failures remain retained. The 124M log is at
`build/optimization-20261011/python-final/final-optional/execution/124m/00_test_compare_rtl_golden/pytest.log`.

The final isolated clean-source reproduction passed 395 required tests, eight
prefill tests and 39 portable ASIC static/mocked tests. Newly compiled runners
used SFU/helper modes 1/1 with fetch disabled/enabled; all eight tiny-model
RTL/golden comparisons and four exact A/B comparisons passed for logical FP16
logits and full KV state. All 428 exported source hashes stayed unchanged during
the run. Existing installed dependencies were reused, not freshly installed.
These repeat checks do not add distinct tests to the 637/639 result or resolve
the PPL failures. Retained evidence is under
`build/optimization-20261011/clean-source-final/`.

### Current numerical quality scope

On 2026-10-13, the separate software quality gate passed a canonical
257-token window with 256 prediction targets using an actually applied QuaRot
transform. The compiled golden simulator and independent W8A16 reference
produced the same perplexity; its increase over FP32 was 2.494193%, within
the declared 5% bound. The report is retained at
`build/optimization-numerical-20261013/quality-quarot-257-v2/report.json`.
That software result does not itself establish hardware quality, supersede the
historical cross-arithmetic PPL failures or promote a default preset.

The repaired hardware replay passed on 2026-10-13 within the accepted bounded
scope: the first three teacher-forced targets of that pinned 257-token window,
using the full compiled attention window of 256. All three live-logit rows and
whole-KV outputs were bit-exact against golden; the two continuation steps used
actual preceding hardware KV dumps. RTL/reference PPL was 1317.182714 versus
original FP32 1371.070346 (-3.930333%), meeting the selected 5% FP32 increase
limit and the unchanged 2% reference PPL, 0.995 cosine and 4/5 top-five limits.
Measured cosine was 1 and every top-five overlap was 5/5. Source and output
hash checks closed successfully. The result is retained at
`build/optimization-numerical-20261013/quality-rtl-replay-v2/report.json`.
Reproduce it with the tracked
[RTL quality CLI](../software/tools/w8a16_rtl_quality_gate.py) and the
[documented prerequisites and command](../software/CODEBASE.md#tools).
The [numerical report](../docs/numerical_quality_results.md) preserves the
earlier failed replay and the exact input scope. This is not a 256-target RTL
or corpus-wide quality result and does not promote a default preset.

### Conformance contracts

The developer profile can run a smaller selection directly, but its optional
skips do not count as passes.

- `software/tools/rtl_cosim.py` serializes a bundle stream into a
  `ProgramBinary` and compares RTL memory/results with the golden simulator.
- It defaults to `--runner synth`; `--runner reference` explicitly selects
  `run_program`, which must be built separately with `make -C rtl/verilator
  run_program`. `--rtl PATH` selects a specific runner executable.
- `test_compare_rtl_golden.py` checks the simulator pin plus the complete
  reference manifest, deterministic bundles, tiny prefill, multistep KV
  continuation and finite-logits checks on the default (zero-weight) fixture,
  and the same comparison on seeded non-zero weights and on a model trained
  in the session. GPT-2 124M is opt-in.
- `test_batched_decode.py` covers tiny decode bundles including packed B=16
  attention and the B=32 multi-M-tile walk, each on zero and on non-zero
  weights.
- `test_multi_token_prefill.py` compares a 16-token dense prefill chunk on
  zero and on non-zero weights.
- `test_verification_contracts.py` pins properties of the gates themselves:
  the number of RTL-executing required tests, and which builds carry
  `SFU_SYNTH_NO_DPI`.

The checked-in `software/tests/fixtures/gen2_reference_manifest.json` pins
73 golden/ISA/assembler/utility source, generator and raw fixture/metadata
files. Verify it without refreshing any expected values:

```sh
PYTHONPATH=software .venv/bin/python software/tools/check_reference_manifest.py
```

Per-op co-simulation uses a 3-ULP allowance for GELU and 0 ULP for other FP16
operations, retaining the native signed-zero and special-value contract.
Differing NaN/Inf encodings do not pass as numerically close. Integer captures
and the batched tiny logits contract are byte-exact. The tiny logits gate
requires finite outputs, identical argmax, near-unit cosine and zero NLL delta.
The opt-in `PYTEST_124M=1` test records the first tensor divergence and logits
metrics and rejects nonfinite outputs even if hardware status is clean. Its
October 12 pass characterized two finite steps without an accuracy threshold:
argmax differed on both steps, minimum cosine was 0.999596715, and the first
tensor divergence was a 1-FP16-ULP difference at `block0_ln1` against its frozen
0-ULP band. This is neither an exact full-model conformance pass nor a language-
quality result. Tiny-model conformance is not proof of full-model accuracy.

Compiler-side `target="rtl-gen2"` validates hardware-supported instructions
before execution. Research INT4/noncausal-softmax paths must use
`research-golden` and are not hardware conformance workloads. See
[software targets and compiler candidates](../software/CODEBASE.md#targets-and-compiler-candidates).

## Generic elaboration gate

```sh
make -C rtl/verilator synth-check
```

This is the only generic shared-core hierarchy/check/stat target. The older
`synth-check-ctrl` partial gate and its black-box stubs were removed after the
full gate became authoritative.

It needs `sv2v` and Yosys and is not part of `verify`. As of 2026-12-28 it,
`make -C rtl/asic yosys-asic` and `make -C rtl/fpga yosys-fpga` have not been
run on the SFU as changed by `584e33c`: `sv2v` is not installed on the
development host, and the CI job that runs them has never run. These gates
check that the design elaborates. They do not simulate it, which is how the
as-synthesized SFU defect stayed green in them.

## Reset and power-up robustness

```sh
make -C rtl/verilator verify-xinit
make -C rtl/verilator verify-xinit XINIT_BENCHES=test_control XINIT_SEEDS="1 2 3 4 5"
```

Every normal build uses `--x-assign fast --x-initial fast` and runs without
`+verilator+rand+reset`, so every register, every SRAM word, every top-level
input and every X assignment starts as 0. `verify-xinit` rebuilds each
`taccel_top` bench of `XINIT_BENCHES` with `--x-assign unique --x-initial
unique` (assertion checker included), one bench at a time under
`build/xinit/`, and runs it five times:

| Run | Plusargs | Start state |
|---|---|---|
| `zero` | `+verilator+rand+reset+0` | all zeros: the control, it must pass like the normal build |
| `ones` | `+verilator+rand+reset+1` | all ones: deterministic, the quickest reproducer |
| `seedN` | `+verilator+rand+reset+2 +verilator+seed+N` | seeded random, N in `XINIT_SEEDS` (default 1 2 3) |

It prints a bench x run table and fails if any run fails; a failed assertion
stops a run like any other failure. The 15 default benches take 6 to 8 minutes
and under 200 MB of transient disk. Things it relies on:

- A bench must pass `argv` to `Verilated::commandArgs` before it builds a
  model. Otherwise the plusargs are dropped and every run silently repeats
  `zero`; the target cannot detect that.
- The harness must drive every DUT input before the first evaluation; inputs
  are randomized like state. `do_reset()` in `include/testbench.h` does it.
- A seed means something only together with the Verilator version: 5.037
  draws from one random stream per process (each model of a bench starts
  differently), 5.055 derives the value from seed and variable (every model
  of a run starts identically). `zero` and `ones` mean the same on both.
- Verilator is two-state: this is random initialization, not X propagation.

First run and triage (2026-12-28; triage on the then 14 benches with
Verilator 5.037; final run of 15 benches x 5 runs on Verilator 5.037 and
5.055, on commit `ffb3e1a` plus the two fixes below):

- Found, bench artifact: `do_reset()` did not drive the AXI slave-side inputs,
  and `AXI4SlaveModel` writes `m_axi_r_valid` only once it has a beat to
  deliver. With the input starting at 1, `taccel_top` takes a phantom R beat
  right after its first AR handshake
  (`fetch_r_valid = m_axi_r_valid & rd_inflight_q & ~dma_r_owner_q`) and
  executes garbage. This one input made 54 of the 56 randomized runs fail; a
  search over all 3613 randomized sites of the generated model found it to be
  the only site that has to start at 0, in every bench. Fixed: `do_reset()`
  now drives every AXI input.
- Found, bench artifact: `test_accum_snapshot_readback` did not pass `argv`
  on. Fixed.
- Not found: a register, SRAM word or X assignment of the design whose
  power-up value changes a checked result, or an assertion that fires under a
  randomized start. With the two fixes all 75 runs pass on both Verilator
  versions.
- Negative control (Verilator 5.037): without the reset of `rd_inflight_q` in
  `taccel_top.sv`, `test_control` fails in `ones` and in all three seeds.
  `test_systolic_query`, which builds a single model, fails only in `ones`:
  three seeds miss a one-bit dependency with probability 1/8, which is what
  the `ones` run is for.
- Negative control of the assertion channel: with the checker's canary,
  `make verify-xinit XINIT_BENCHES=test_sva_scenarios
  XINIT_ARGS_test_sva_scenarios='done_post +sva_selftest'`, every run stops on
  `a_selftest_canary` and the table shows `FAIL(134)` in all five columns.

Not covered, so still untriaged:

- `run_program*`, the standalone FP32 / decode / fetch / `systolic_array`
  benches, the QKT replay and padded binaries, the gen-2 fixture replays and
  the `--vectors` / `--ln-vectors` modes are not in `XINIT_BENCHES`.
- This is not a reset audit. The RTL has registers without a reset (the SRAM
  read registers and memories, helper and SFU datapath stages, the FP32
  pipeline stages); the benches pass with all of them random, which says they
  do not reach a checked result in these tests, not more.
- Three seeds plus all-ones per bench is a small sample of the start states.

## Coverage

```sh
make -C rtl/verilator coverage
make -C rtl/verilator coverage COVERAGE_BENCHES="test_control test_dma"
make -C rtl/verilator coverage COVERAGE_EXTRA_BENCHES="test_systolic_vectors"
make -C rtl/verilator coverage COVERAGE_RESUME=1
```

`coverage` rebuilds each bench of `COVERAGE_BENCHES` with
`--coverage-line --coverage-toggle` under `build/cov/`, one bench at a time,
runs it, merges the results and writes a per-source-file table to
`build/cov/coverage_summary.txt` (`software/tools/coverage_summary.py`).
Nothing tracked is modified and the normal build tree is not touched.

- It is a report. There is no threshold, and it is not part of `verify`.
- The target fails if a bench does not build, does not pass, produces no
  coverage data or carries the wrong `SFU_SYNTH_NO_DPI` setting, or if the
  merged data is empty. An empty or partial report cannot look like success.
- It measures the design, so the assertion checker is left out of the
  coverage builds. Assertions are not checked during a coverage run.
- `COVERAGE_RESUME=1` keeps the benches that already passed. It does not look
  at what changed since; after an RTL or bench change run without it.
- Use Verilator 5.055 (`VERILATOR=/path/to/verilator`). The default list
  took 46 minutes there at 4 jobs (`INSTR_JOBS`) and needed at most about
  480 MB under `build/cov`. Verilator 5.037 is much slower under toggle
  coverage (84 minutes for the 18 benches that existed when it was measured)
  and counts toggle points differently, so numbers are comparable only
  within one version.
- A bench writes its data when it tears a model down through
  `include/tb_coverage.h`. A new bench that does not use it shows up as
  `NO_DATA`.

The default list is 19 benches: the `taccel_top` benches of `verify-xinit`,
`test_decode`, the two fetch benches, and the tiny co-simulation through
`run_program_synth`. The standalone FP32 benches, `test_sfu_vectors`, the QKT
replay binaries and the other program runners are not in it;
`test_systolic_vectors` and the LayerNorm vector runs are opt-in through
`COVERAGE_EXTRA_BENCHES` because of their cost. The baseline numbers and what
they leave out are in
[the project status](../docs/project_status.md#coverage-baseline-report-only).

## Bug-injection probe

```sh
python software/tools/mutation_probe.py --list
python software/tools/mutation_probe.py --only sync_sfu --only mul_tie
python software/tools/mutation_probe.py --check-baseline --json probe.json
```

`software/tools/mutation_probe.py` keeps the suite honest. Its table holds
small, realistic RTL mistakes (an off-by-one, a dropped tie-to-even, a missing
busy term). The probe applies them one at a time to a temporary copy of the
sources, runs the make targets that are expected to notice, and reports
which one failed. The checkout is never modified. Run it from the repository
root; it needs only the standard library, plus whatever the gates need.

| Exit status | Meaning |
|---|---|
| 0 | Every selected bug was caught by at least one gate |
| 1 | At least one bug survived: all of its gates built and stayed green |
| 2 | The run is incomplete: a pattern no longer applies, a gate is not a make target, a bug broke the build instead of a test, a gate timed out, or the baseline is red |

- "Caught" means the gate's binaries built and the run of the gate then
  failed. A bug that breaks the build is reported as BUILD-BROKEN and proves
  nothing about the tests.
- `--check-baseline` re-runs every gate that reported a catch on the
  unmodified copy and stops if it is red there too. Use it whenever the
  environment is not known to be green: a gate that fails for an unrelated
  reason would otherwise be named as the catcher.
- `--full` runs all of `verify-rtl` for each selected bug instead of the
  gates named in the table. `--describe` prints the table with each entry's
  files, gates and description.
- It uses one work tree, reused for every entry and never in parallel.
  Expect about 175 MB while one `taccel_top` binary is being built and
  several times that for a gate that needs several binaries; the peak is
  printed at the end, and `--max-work-mb` bounds it.
- `software/tests/test_mutation_probe.py`, part of the required profile,
  checks that every entry still applies to the current sources exactly once
  and that every gate it names is a real make target.

To add an entry, append a `_mut(...)` call with the cheapest gates that should
catch it, cheapest first. Results of the table are in
[the project status](../docs/project_status.md#bug-injection-table).

## Performance measurement

Build:

```sh
make -C rtl/verilator run_program_synth
```

Measure direct cycle counts:

```sh
PYTHONPATH=software .venv/bin/python software/tools/bench_decode_cycles.py \
  --positions 0,63,255,511 --batch 1 --out-dir /tmp/taccel-decode-report
PYTHONPATH=software .venv/bin/python software/tools/fast_gate_b16.py \
  --batch 16 --position 510 --out /tmp/taccel-b16-report.json
```

These commands require the converted GPT-2 fixture and measure standalone
decode shapes with zero-filled historical KV, not representative model
quality. Supply `--fixture PATH` for another compatible checkpoint.
`--compiler-optimizations` accepts comma-separated `CompilerOptions` names;
the empty default is the corrected compiler baseline. For an actual matched
gate, add `--baseline-report PATH` to `fast_gate_b16.py`. Without that input it
reports a measurement, not a passed performance comparison. The gate compares
checkpoint/calibration hashes, shape, memory pacing, compute modes, actual
logits and cycle regression; finite outputs are required on both rails.

`optimization_matrix.py` retains program images, command lines, raw logs,
runner JSON and full data-region dumps for baseline/candidate experiments. It
separates zero-KV shape cases from contiguous teacher-forced prefill/decode
sequences, checks immutable weights, and compares logical FP16 logits plus
the complete KV image. Its default candidate enables all compiler options;
that is an experiment configuration, not a change to compiler defaults.

Performance reports must include:

- source commit/dirty identity and checkpoint, calibration, program and runner hashes;
- batch and position/context;
- direct step cycles and cycles per token;
- actual SFU/helper/fetch configuration;
- read-beat pacing and its write-channel limitation;
- explicitly assumed clock, if converting to tokens/second;
- actual FP16 DRAM logits hash, finite counts and vocabulary shape;
- requested PTQ preset and separately recorded transform execution;
- DMA/systolic co-busy and Port-A lost-write/violation counters for an
  overlap change;
- instruction-read count, systolic phase counts, and accepted DMA read/write
  beats, bursts and bytes.

`summary.logits` is a legacy INT32 ACCUM diagnostic. It is not the decoder's
FP16 logits; the current tools dump the latter from its declared DRAM region
and exclude padded vocabulary columns. Matching hashes of nonfinite outputs
cannot justify performance promotion. `--require-finite-logits` also turns a
standalone shape measurement's nonfinite outputs into a failure.

The direct bundle path does **not** execute the separate QuaRot weight
rotation. `weight_only_int8_quarot` is the historical requested preset name,
not proof of a transformed checkpoint. New reports record
`ptq_transforms.quarot.applied_in_bundle_build=false`, while prior checkpoint
transform history remains unverified. Historical-report clarification
sidecars preserve the original source/runner hashes and measured values.

Logical decoder MAC estimates count canonical unpadded projection, attention,
MLP and vocabulary work. They exclude PTQ transforms, SFU/helper operations and
padding. Ratios against `256 * compute_steps` and `256 * total_cycles` require
the corresponding nonzero counters; these are algorithmic capacity ratios,
not measured array utilization or ISA operation counts.

The shared validator rejects faults, timeout/parse errors, nonempty runner
violations, lost SRAM accesses, and inconsistent phase/DMA accounting.
`instruction_read_count` measures fetch requests, not retired instructions.

`--beat-interval N` spaces read beats in core cycles. The model's write channel
is not throttled by that option, and read/write channels are independent. This
is a read-bandwidth sensitivity model, not shared fixed-total-GB/s DRAM.
No clock is inferred by default: use `--fmax-mhz` only for a labeled assumed
tokens/second conversion.

The historical 34.41 MHz number is not current full-chip timing sign-off after
the July pipeline integration. See
[`docs/project_status.md`](../docs/project_status.md).

## Adding a bench

1. Build on `include/testbench.h` and `tbutil::SimHarness`.
2. Add happy, boundary, and fault cases.
3. Cover dispatch/busy/SYNC behavior for asynchronous engines.
4. Add the source and all relevant headers to the Makefile prerequisites.
5. Add the target to `VERIFY_RTL_TARGETS`. Nothing else makes `verify` or CI
   run it.
6. Pass `argv` to `Verilated::commandArgs` before constructing a model, and
   tear models down through `include/tb_coverage.h`, so that `verify-xinit`
   and `coverage` can use the bench.
7. If every case of a run can be skipped, exit 77 in that case. Do not print
   a pass.
8. Negative-control the new check: deliberately break the behavior and
   confirm the bench fails. Where the break is a small RTL edit, add it to the
   bug-injection table so the control is repeatable.
9. Add a program-level gate only when the contract crosses module boundaries.
