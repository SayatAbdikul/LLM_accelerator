# LLM Accelerator (TACCEL)

TACCEL is a research LLM inference accelerator with a SystemVerilog core and
a Python compiler/runtime stack. The maintained compute path is GPT-2-class
decoder inference with INT8 weights, FP16 activation storage, INT32 systolic
accumulation, and FP32 internal special-function arithmetic.

The hardware contains a 16×16 INT8 systolic array, an optional 16-lane vector
unit, a DMA engine, a blocking helper engine, a synthesizable SFU, three
on-chip SRAMs, and an in-order issue unit. The
software provides the ISA, assembler, model frontends, quantization, compiler,
golden simulator, host runtime, fixtures, and RTL co-simulation tools.

The compiler uses the array by default. On a core with `GEMV_ENABLE=1`,
`CompilerOptions(qkt_vector=True)` allows [single-query attention](experiments/attention/README.md#integrated-vector-execution)
to read cached keys in token order. The option leaves prefill, projections
and feed-forward layers on their existing paths.

For batch-one decode, build with `STREAM_GEMV_ENABLE=1` and select
`CompilerOptions(stream_gemv=True)`. [Streaming matrix-vector multiplication](software/docs/isa_spec.md#streaming-matmul)
consumes INT8 weights as they arrive from DRAM. The 16 lanes update
16 output channels per accepted 128-bit read. This avoids a weight-buffer
write and read for each beat. It keeps the same DRAM weight traffic.
GPT-2 uses this path for Q, K, V, the attention output, both feed-forward
projections and the language model head. Small Llama and Qwen2 decoders
also stream their linear layers. Prefill and larger batches retain the
array schedule. Unsupported tiles and integer accumulation use the array.
The option works independently of `qkt_vector` and `key_prefetch`.

To test both hardware configurations, use separate build directories.
The commands below use 16 MiB of simulated DRAM for synthetic cases.
Run them from the project root with the Python environment active.

```sh
work=$(mktemp -d)
make -C rtl/verilator -j1 BUILD_DIR="$work/off" DRAM_SIZE_124M=16777216 run_program_synth
make -C rtl/verilator -j1 BUILD_DIR="$work/on" DRAM_SIZE_124M=16777216 \
  VERILATOR="verilator -GSTREAM_GEMV_ENABLE=\"1'b1\"" run_program_synth
export TACCEL_STREAM_RUNNER="$work/on/run_program_synth/Vtaccel_top"
export TACCEL_NO_STREAM_RUNNER="$work/off/run_program_synth/Vtaccel_top"
PYTHONPATH=software python -m pytest -qs software/tests/test_stream_gemv.py
```

The fixed-address tests print cycles for a generated one-layer GPT-2
decoder. The width-768 case uses 12 heads, a small vocabulary and 17
live keys. It tests read intervals of one and four cycles per beat.
The runner reports `stream_gemv_dispatches`, `stream_gemv_beats` and
`stream_gemv_cycles` when a stream runs. The last counter is part of
systolic busy time and includes DMA stalls and result writes.

The [small Llama and Qwen2 decoder](software/docs/modern_decoder.md) adds
grouped-query attention, rotary position encoding, RMS normalization and a
gated feed-forward layer. It compiles local model tensors into complete
prefill and decode programs. The examples use generated weights.

> **Documentation state:** October 13 numerical changes against `ffd71e8`;
> current validation is tracked in [the numerical report](docs/numerical_quality_results.md).
> October 11–12 performance evidence remains in [the milestone report](docs/optimization_results.md).
> Start with [the current project status](docs/project_status.md) and
> [documentation index](docs/README.md). Dated plans and measurement reports
> are retained as historical evidence and are labeled accordingly.
> The verification entry points, the defects they found and the open items
> were added on 2026-12-28 and are in
> [the project status](docs/project_status.md#december-verification-hardening-2026-12-28).

## Current status

| Area | Current state |
|---|---|
| Primary workload | GPT-2 124M / nanoGPT-format causal decoder; the older DeiT frontend remains available but is not the active optimization target. |
| Additional decoders | Small dense Llama and Qwen2 models with shared key/value heads. See [supported shapes and validation](software/docs/modern_decoder.md). |
| Numeric path | W8A16: INT8 weights, FP16 activation storage, INT32 accumulators, FP32 SFU internals. The KV cache is stored as INT8. |
| RTL | Both SFU modes passed lint after the decoder extension. The FPGA and ASIC wrappers passed `sv2v` conversion. The new row controller passed a Yosys structural check. The last full mode-1 hierarchy check predates these changes. Whole-chip synthesis and physical timing remain open. |
| ISA | Fixed 64-bit, big-endian instructions. Six generation-1 SFU opcodes are retired. The RTL implements the causal generation-2 path; `SOFTMAX_FP32` (`0x1C`) remains software/golden-only and is illegal in RTL. |
| Verification | `make -C rtl/verilator verify` runs every native bench and the required software and RTL-versus-golden profile. Since 2026-12-28 the mandatory co-simulation runs the design as synthesis builds it, on non-zero and locally trained weights as well as the zero-weight default fixture, with a simulation-only assertion checker bound in. Measured counts, the RTL defects this found, and what is still open or was not run (any timing analysis of the SFU fix; decisions on several findings) are in [the project status](docs/project_status.md#december-verification-hardening-2026-12-28). |
| Numerical quality | The selected QuaRot W8A16 preset passes the 5% FP32-relative limit on 256 software targets (+2.494%). The agreed three-step RTL continuation produces exact logits/whole KV. This is not corpus-wide or full-window RTL quality proof. |
| Performance | Corrected mode-1 baselines and opt-in compiler/fetch A/B reports replace ambiguous historical runner provenance. No current full-chip post-layout fmax, power, or achieved tokens/second is established. |
| Physical target | SKY130 is the measured ASIC research path. The FPGA directory is an elaboration-ready wrapper skeleton; no board or vendor flow is selected. |

## Repository layout

```text
LLM_accelerator/
├── software/
│   ├── taccel/
│   │   ├── isa/                 # Opcodes, instruction classes, encoding
│   │   ├── assembler/           # Text assembly and ProgramBinary/ProgramBundle
│   │   ├── compiler/            # Frontends, IR, tiling, allocation, W8A16 lowering
│   │   ├── quantizer/           # W8/W4 research quantizers and calibration helpers
│   │   ├── golden_model/        # Sequential ISA simulator
│   │   └── runtime/             # HostRunner, PPL evaluation, fixtures, spec decode
│   ├── tests/                   # Mandatory core plus optional fixture/quality tests
│   ├── tools/                   # Co-sim, profiling, conversion, evaluation CLIs
│   └── docs/                    # ISA contract and historical quantization records
├── rtl/
│   ├── common/
│   │   ├── src/                 # Shared synthesizable accelerator RTL
│   │   └── filelists/core.f     # Source of truth for shared RTL compilation units
│   ├── verilator/               # Primary native RTL benches and program runners
│   ├── asic/                    # SKY130 wrappers and synth/STA/PNR scripts
│   ├── fpga/                    # FPGA wrapper and elaboration stubs
│   └── synth/                   # Generic synthesis gate and campaign records
└── docs/                        # Current status plus dated architecture reports
```

The dormant Cocotb suite, obsolete control-only synthesis gate, retired
generation-1 SFU implementation, and invalid QKT-history bench were removed in
`3486c01`. Native Verilator is the only supported RTL simulation framework.

## Quickstart

Create the Python environment from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r software/requirements.txt
```

RTL builds additionally require Verilator. Synthesis gates require `sv2v` and
Yosys. The ASIC timing scripts require a SKY130 installation plus OpenSTA or
OpenROAD, depending on the selected flow.

Tool versions. The benches have been built and run with Verilator 5.037 and
5.055; which gate ran on which version is in
[the project status](docs/project_status.md#verilator-versions). The CI
workflow (`.github/workflows/verify.yml`) pins Verilator 5.055 and Yosys from
oss-cad-suite 2026-11-23, `sv2v` v0.0.13 and Python 3.12. Its default jobs
and its nightly jobs each passed on their first run on 2026-12-28
([details](docs/project_status.md#first-ci-run)). `sv2v` is not installed on
the development host, so the elaboration gates below run only in CI.

### Run everything

```sh
make -C rtl/verilator verify
```

This is the single entry point. It runs `verify-rtl` and then `verify-cosim`:

- `verify-rtl` builds and runs every native Verilator bench in the Makefile:
  the six benches of `all`, the mode-1 and as-synthesized builds, the buffered
  DMA and fetch configurations, the chained systolic and QKT benches, every
  FP32 primitive bench, the generated MATMUL and SFU vector gates, and the
  assertion scenario bench.
- `verify-cosim` builds the mode-1 program runner, generates the tiny fixture
  if it is missing, validates it, and runs the required pytest profile, which
  contains the RTL-versus-golden co-simulation.

`PYTHON` defaults to `../../.venv/bin/python`, the environment created above.
To use another interpreter pass an absolute path or a bare command name
(`PYTHON=/abs/path/to/python`); a relative path is resolved from
`rtl/verilator`. Add `-j8 -k -Otarget` to run benches in parallel; the C++
compile of each bench stays serial. The QKT replay and padded benches need an
external dataset; without it they print `SKIPPED (not a pass)` and `verify`
still succeeds, unless `REQUIRE_QKT_REPLAY=1` is set. Details and the
remaining targets (`coverage`, `verify-xinit`, the bug-injection probe) are in
[the RTL testbench guide](rtl/TESTBENCHES.md).

`verify` does not run the `sv2v`/Yosys elaboration gates, the optional pytest
cases, or anything that needs the converted GPT-2 checkpoint.

### Run the software tests

The required profile needs the deterministic tiny fixture and a freshly built
mode-1 runner. Generate a missing fixture, validate it, and build the runner:

```sh
test -f software/tests/fixtures/generated/nanogpt_shakespeare_char_d128_l2.pt || \
  PYTHONPATH=software .venv/bin/python software/tools/train_tiny_fixture.py
PYTHONPATH=software .venv/bin/python software/tools/train_tiny_fixture.py --validate-only
make -C rtl/verilator run_program_synth
```

The conditional generation command writes the ignored tiny checkpoint only
when it is absent. The tracked `*.pt.json` metadata is the fixture's pin: it
holds `provenance.payload_sha256`, a hash of the tensors and config that does
not depend on the torch version or the machine's paths, so generating the
fixture leaves tracked files unchanged. A mismatch fails validation, and the
generator refuses to overwrite an existing pin; investigate it instead of
replacing the pin. `--repin` exists for a deliberate replacement and changes
the pin for everyone.

```sh
PYTHONPATH=software .venv/bin/python -m pytest -q software/tests
PYTHONPATH=software .venv/bin/python -m pytest -q software/tests --verification-profile required
```

Useful optional gates:

```sh
PYTHONPATH=software PYTEST_SLOW=1 .venv/bin/python -m pytest -q software/tests
PYTHONPATH=software PYTEST_124M=1 .venv/bin/python -m pytest -q \
  software/tests/test_compare_rtl_golden.py
```

The required profile selects the release core and fails skipped mandatory
gates. The full developer suite also contains fixture- and environment-dependent
tests. Use a clean checkout on the same machine as the comparison baseline when evaluating an
unrelated change; see [project status](docs/project_status.md) for the most
recent verified scope.

### Speed up repeated simulations

The program runner reads regular files directly into simulated DRAM. It
writes dumps and tensor snapshots as it goes. Use a regular file for large
programs because the loader must buffer a pipe to check its length.

For repeated runs, Clang can optimize the simulator using an execution
profile. This optional build needs two compilations and a matching
`llvm-profdata`. With the tiny fixture above, run these commands from the
project root.

```sh
work=$(mktemp -d)
PYTHONPATH=software .venv/bin/python software/tools/rtl_cosim.py --out "$work/train.bin"
make -C rtl/verilator run_program_synth_pgo BUILD_DIR="$work" PGO_PROGRAM="$work/train.bin"
PYTHONPATH=software .venv/bin/python software/tools/rtl_cosim.py --cosim \
  --rtl "$work/pgo/use/run_program_synth/Vtaccel_top"
```

Use a fresh directory for each profile. Select a short program with
embedded inputs that exercises the operations you use most. The build
checks that both passes halt with identical summaries. Use the standard
runner as a control on a second program. Compare output bytes and cycle
counts before timing larger workloads. Keep the fast executable and its
`Vtaccel_top__verFiles.dat` together for tools that check build settings.

### Run the native RTL gates

```sh
make -C rtl/verilator all
make -C rtl/verilator test_sfu_synth test_helpers_synth
make -C rtl/verilator test_dma_buffer test_fetch_buffer test_fetch_no_buffer
make -C rtl/verilator test_systolic_array_chained test_systolic_qkt
make -C rtl/verilator test_fp32_div_p6 test_fp32_sqrt_p6
make -C rtl/verilator test_fp32_exp_p18 test_fp32_gelu_p33
```

`all` runs the main decode/control/DMA/helper/SFU/systolic benches with both
engines in reference (DPI) mode. It is a fast subset, not the gate: the
mode-1 and as-synthesized datapaths, split QKT, chained-array, FP32
primitive, generated-vector and assertion-scenario gates are separate
targets, and `verify-rtl` runs all of them. QKT replay and padded cases are
reported as `SKIPPED (not a pass)` when their external replay directory is
unavailable. See [the RTL testbench guide](rtl/TESTBENCHES.md).

### Run the RTL-versus-golden gates

```sh
make -C rtl/verilator run_program run_program_synth
PYTHONPATH=software .venv/bin/python -m pytest -q \
  software/tests/test_compare_rtl_golden.py \
  software/tests/test_batched_decode.py
```

The tiny decoder fixture is the conformance target with frozen per-op FP16
ULP bands. Its default weights are all zero in attention and the MLP, so the
required profile also runs the same comparison on seeded non-zero weights and
on a model trained in the test session. Scheduling A/B changes require
identical logical RTL outputs and KV bytes. Historical GPT-2 124M captures
reached FP16 non-finite values; the optional quality gate requires finite
logits and cannot pass merely because non-finite hashes match. Shape-only
cycle measurements are not an accuracy claim.

### Run RTL elaboration gates

```sh
make -C rtl/verilator synth-check
make -C rtl/asic yosys-asic
make -C rtl/fpga yosys-fpga
```

The first command elaborates the complete shared core. The ASIC and FPGA
commands elaborate their wrappers and target-specific memory bindings. They
are not substitutes for placement, routing, DRC, or board bring-up, and they
do not simulate anything. They need `sv2v`, which is not installed on the
development host, so they run only in the CI workflow. They passed there on
2026-12-28, on the SFU as changed by `584e33c`.

### Run the golden-model demo

```sh
.venv/bin/python software/run_gpt2.py \
  software/tests/fixtures/generated/gpt2_converted_nanogpt.pt \
  --prompt-ids 0,1,2 --max-new-tokens 4
```

The converted checkpoint is optional repository data; commands that need it
will skip or fail clearly when it is absent.

### Evaluate perplexity

```sh
PYTHONPATH=software .venv/bin/python \
  software/tools/evaluate_gpt2_perplexity.py \
  software/tests/fixtures/generated/gpt2_converted_nanogpt.pt \
  --tokenizer-dir software/tests/fixtures/generated/hf_gpt2 \
  --calibration-text software/tests/fixtures/generated/wikitext2_stage5_calibration.txt \
  --eval-text software/tests/fixtures/generated/wikitext2_stage5_eval.txt \
  --max-eval-tokens 257
```

Omitting `--ptq-preset` selects the evaluator default
`output_aware_mlp_lm_head_0_11_pc_full_bc`. Performance fixtures use the
separate frozen `weight_only_int8_quarot` configuration; do not compare their
results without naming the preset.

## Architecture

### RTL

- `taccel_top.sv` connects fetch, control, engines, SRAM ports, AXI, faults,
  and observability counters.
- `fetch_unit.sv` fetches fixed 8-byte instructions over a 128-bit AXI read
  channel.
- `control_unit.sv` issues in order. DMA may overlap the systolic engine;
  helper and SFU operations are serialized by the current scheduler. HALT is a
  full barrier: `done` rises only when every engine is idle, and a fault from
  an engine still in flight is reported instead of `done`. A MATMUL outside
  the supported buffer placements (both operands in WBUF with more than one
  K tile, an operand in ACCUM, a destination outside ACCUM) is not dispatched
  and faults with `FAULT_UNSUPPORTED_OP`.
- `dma_engine.sv` performs burst LOAD/STORE operations and the INT8
  transpose-LOAD used for K-cache materialization. A transposed LOAD must be
  a whole number of 16-row stripes with at most 64 columns; any other
  geometry faults with `FAULT_UNSUPPORTED_OP` before a DRAM read is issued.
  The exact rules are in `software/docs/isa_spec.md`.
- `systolic/` implements the chained 16×16 INT8 array and INT32 tiled
  accumulation.
- `stream_gemv.svh` implements [MATMUL.S](software/docs/isa_spec.md#streaming-matmul).
- `gemv_controller.svh` implements [MATMUL.V](software/docs/isa_spec.md#vector-matmul).
  The vector unit shares the array's issue slot, memory ports and SYNC bit.
  A running vector can overlap a direct DMA load to a disjoint WBUF region.
  Use [key prefetch](experiments/evaluation/README.md#key-prefetch) to schedule
  that transfer across packed attention heads.
- `sfu_decoder_row.svh` implements [RMSNORM, ROPE and SWIGLU](software/docs/isa_spec.md#single-row-decoder-operations).
  It shares the special-function unit's exponent, square root and divider pipelines.
- `blocking_helper_engine.sv` implements the retained generation-1 helper
  operations: REQUANT, REQUANT_PC, SCALE_MUL, VADD, and DEQUANT_ADD.
- `sfu_engine.sv` implements the active generation-2 W8A16 path. Long
  exponential, GELU, divide, scale-write, dequant, and LayerNorm paths are
  pipelined; `fp32_exp_p18` and `fp32_gelu_p33` are integrated.
- `memory/sram_subsystem.sv` provides ABUF 128 KiB, WBUF 256 KiB, and ACCUM
  64 KiB. Port S is the systolic engine's own read/write channel: it carries
  the destination (ACCUM drain) accesses and the src2 reads when src2 is not
  WBUF. A same-cycle Port A/S access to the same buffer faults with
  `FAULT_SRAM_OOB`.

Core parameters are `SYS_DIM=16`, `AXI_DATA_W=128`, four 56-bit address
registers, and sixteen FP16 scale registers.

### Software

1. `isa/` defines the 64-bit encoding and instruction validation.
2. `assembler/` produces `ProgramBinary` and relocatable two-stream
   `ProgramBundle` images.
3. `compiler/` converts DeiT or nanoGPT/GPT-2 graphs into tiled programs,
   including KV-cache layout, runtime patch sites, packed attention, and
   chunked prefill.
4. `quantizer/` and `runtime/calibration/` provide the W8/W4 research and PTQ
   machinery.
5. `golden_model/` executes programs sequentially and provides trace tensors.
6. `runtime/HostRunner` patches embeddings, KV bases, and causal context for
   prefill, batched decode, chunked prefill, and optional speculative decode.

See [the software codebase guide](software/CODEBASE.md) and
[the current ISA specification](software/docs/isa_spec.md).

## Performance

Historical cycle measurements are retained for context:

| Shape | Position | Step cycles | Cycles/token |
|---|---:|---:|---:|
| B=1 decode | 511 | 18,318,261 | 18,318,261 |
| B=16 decode | 510 | 49,998,042 | 3,124,878 |

These measurements use the historical `run_program_synth --fast-beats` build
through `451e7df`; helper-mode provenance is not verified. Their historical
"logits hashes" actually label an INT32 ACCUM diagnostic, not FP16 decoder
logits. Use [the October report](docs/optimization_results.md) for corrected
configuration, actual DRAM-output hashes, and matched candidates.
The formerly quoted 34.41 MHz post-PNR number excluded several later-integrated
long paths and must not be presented as current full-chip closure or used as
an achieved-throughput conversion.

For fresh measurement:

```sh
make -C rtl/verilator run_program_synth
PYTHONPATH=software .venv/bin/python software/tools/bench_decode_cycles.py \
  --positions 0,63,255,511 --batch 1
PYTHONPATH=software .venv/bin/python software/tools/fast_gate_b16.py \
  --batch 16 --position 510
```

Do not report tokens/second from a cycle result without naming the clock and
DRAM model. `--fast-beats --beat-interval N` supplies one 128-bit read beat
every N core cycles; writes are independently unthrottled. It is not a shared
fixed-total GB/s memory controller.

## Known gaps

- A current full-SFU/full-chip post-layout timing result is still needed. The
  latest whole-lane rerun exceeded the available 15 GB host memory.
- ASIC SRAM macro composition, IO cells, full-chip PNR, DRC, and LVS are not
  complete.
- No FPGA board, clock IP, memory controller, or constraints set is selected.
- `SOFTMAX_FP32` (`0x1C`) is accepted by Python encoding/golden execution but
  rejected by RTL. Supported causal decoder graphs use
  `MASKED_SOFTMAX_FP32`; the noncausal contract still needs a product decision.
- Python supports packed INT4 weights for ordinary MATMUL. The array uses
  INT8 weights. MATMUL.V, MATMUL.S and single-row decoder operations reject the INT4
  bit. Hardware-target compilation rejects W4 and noncausal `SOFTMAX_FP32`.
- The verification work of 2026-12-28 leaves open items: the as-synthesized
  SFU fix has had no timing analysis, and
  several findings need a decision (masked-softmax accuracy off its
  fixture, the MATMUL destination rule, a GELU constant). The list is in
  [docs/project_status.md](docs/project_status.md#open-items-and-decisions).
- The broad Python suite still includes optional large fixtures and long
  perplexity tests. Stale Stage-5, embedding, provenance, and trained-reference
  regressions were repaired without weakening numerical tolerances. Current status is recorded in
  [docs/project_status.md](docs/project_status.md).

## Documentation

- [Documentation index](docs/README.md)
- [Current project status](docs/project_status.md)
- [Optimization implementation and results](docs/optimization_results.md)
- [Current W8A16 numerical quality evidence](docs/numerical_quality_results.md)
- [Code exploration roadmap](docs/code_exploration_roadmap.md)
- [ISA specification](software/docs/isa_spec.md)
- [ISA freeze and amendment record](software/docs/isa_generation_freeze.md)
- [Software architecture](software/CODEBASE.md)
- [RTL testbench guide](rtl/TESTBENCHES.md)
- [ASIC flow](rtl/asic/README.md)
- [FPGA flow](rtl/fpga/README.md)
- [Generic RTL elaboration gate](rtl/synth/BASELINE.md)

## License

No license file is present. Contact the repository owner before depending on
or redistributing the project.
