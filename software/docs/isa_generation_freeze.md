# ISA generation freeze — generation 2

**Decision locked:** 2026-05-15
**Contract status:** effective and implemented for the causal W8A16 target
**Last documentation reconciliation:** 2026-09-03; tiny-model conformance
wording, implementation status and revision log amended 2027-01-01

This record freezes the maintained hardware-target ISA generation and records later compatible
amendments. The exact current field layout and support matrix live in
[`isa_spec.md`](isa_spec.md).

## Frozen decision

The maintained hardware-target architecture is generation 2:

- INT8 weights and INT8 systolic inputs;
- INT32 systolic accumulation;
- FP16 inter-layer activation storage;
- FP32 internal dequantization, residual, LayerNorm, GELU, softmax, and scale
  arithmetic;
- dynamic per-matmul activation scaling;
- causal attention configured by `CONFIG_ATTN`.

Generation 2 replaced the old generation-1 INT8-I/O SFU path. Reverting to
generation 1 would invalidate the maintained W8A16 compiler, dynamic scaling,
and the validated quality path.

## Normative hardware opcode set

The frozen GPT-2 causal target requires:

### Infrastructure

- `HALT`, `SYNC`;
- `CONFIG_TILE`, `CONFIG_ATTN`, `SET_SCALE`;
- `SET_ADDR_LO`, `SET_ADDR_HI`;
- `LOAD`, `STORE`, `BUF_COPY`;
- `MATMUL`.

`NOP` remains a legal conventional no-op although compiler bundles do not
normally need it.

### Generation-2 operations

| Opcode | Name | Hardware contract |
|---:|---|---|
| `0x17` | DEQUANT_ACCUM_FP32 | INT32 ACCUM to FP16 activation storage |
| `0x18` | QUANT_FP32_INT8 | FP16 activation storage to INT8 |
| `0x19` | VADD_FP32 | FP32-internal residual add, FP16 storage |
| `0x1A` | LAYERNORM_FP32 | FP32-internal LayerNorm, FP16 storage |
| `0x1B` | GELU_FP32 | FP32-internal GELU, FP16 storage |
| `0x1D` | MASKED_SOFTMAX_FP32 | Causal softmax using `CONFIG_ATTN` |
| `0x1E` | DEQUANT_ACCUM_FP32_SCALED | Per-channel dequant × dynamic activation scale + folded bias |
| `0x1F` | MAX_ABS_REDUCE_FP32 | Produce quant/dequant scale pair |

All eight operations require R-type `flags[0]=1` in RTL. The older
FP32-storage form (`flags[0]=0`) remains modeled in Python for research but is
not part of the hardware target.

`SOFTMAX_FP32` (`0x1C`) is not normative. Python retains the class and golden
implementation for noncausal experimentation, but RTL treats it as
`FAULT_ILLEGAL_OP`. Supported GPT-2 graphs emit `MASKED_SOFTMAX_FP32`.

## Retired and compatibility opcodes

### Retired generation-1 SFU

These six opcodes are permanently retired:

- `0x0E SOFTMAX`;
- `0x0F LAYERNORM`;
- `0x10 GELU`;
- `0x12 SOFTMAX_ATTNV`;
- `0x15 MASKED_SOFTMAX`;
- `0x16 MASKED_SOFTMAX_ATTNV`.

RTL has rejected them since 2026-05-23, and since `a3252ca` (2026-12-28)
with the specified `FAULT_ILLEGAL_OP`; until then it reported
`FAULT_BAD_BUF`. As of `3486c01`, Python instruction
classes, assembler syntax, compiler emission, golden execution, and legacy
tests are also removed. Their enum names remain only to preserve numeric
allocation and diagnose old binaries.

### Retained helper compatibility

The following generation-1 helper opcodes remain legal in RTL:

- `0x0B REQUANT`;
- `0x0C SCALE_MUL`;
- `0x0D VADD`;
- `0x11 REQUANT_PC`;
- `0x13 DEQUANT_ADD`.

They are non-normative for the primary W8A16 bundle but remain implemented by
`blocking_helper_engine.sv` for compatibility and selected diagnostics.

## Frozen numeric and layout contracts

### Instruction and addressing

- Instructions are fixed at 64 bits and serialized big-endian.
- The opcode is bits `[63:59]`.
- SRAM offsets and lengths use 16-byte units.
- Four address registers hold 56-bit DRAM byte addresses.
- ABUF/WBUF/ACCUM are 128/256/64 KiB respectively.

### W8A16 flag

For generation-2 R-type operations:

- `flags=1`: FP16 activation storage, FP32 internal arithmetic; normative RTL.
- `flags=0`: FP32 activation storage; Python research path only.

For `DEQUANT_ACCUM_FP32_SCALED` with `flags=1`, `src2` contains `2N` FP16
values: `N` per-channel scales followed by `N` biases. The epilogue computes

```text
int32_accum * per_channel_scale * activation_scale + bias
```

before one FP16 cast. This avoids an intermediate FP16 rounding step.

### Dynamic scale pair

`MAX_ABS_REDUCE_FP32` writes:

```text
S[sreg]   = 127 / max(max_abs, epsilon)
S[sreg+1] = max(max_abs, epsilon) / 127
```

The first scale feeds quantization; the second restores real units after the
next matmul.

### Causal mask

`CONFIG_ATTN` stores `query_row_base`, `valid_kv_len`, and two mode bits.
`MASKED_SOFTMAX_FP32` applies the selected causal and valid-length predicates.
This context is mandatory and persistent until replaced or reset.

### Exact SFU row count

The 2026-07-10 `m_exact` amendment assigns `CONFIG_TILE[27:16]`:

- zero preserves the original padded `(M+1)×16` row count;
- nonzero gives the exact SFU row count.

Ordinary MATMUL and helper engines use padded tile geometry. The default
zero encoding preserves old words byte-for-byte.

### Optional vector MATMUL

The 2026-12-29 amendment assigns the previously illegal MATMUL combination
`src2_buf=3` and `sreg=15` to [MATMUL.V](isa_spec.md#vector-matmul).
The extension reads one signed INT8 query and token-major keys.
It requires `m_exact=1` and overwrites only the corresponding INT32 score row.
It shares the array's SYNC bit. The controller can overlap a later disjoint
WBUF load with vector execution. This scheduling change preserves all encodings.
The default compiler target uses ordinary MATMUL.

### Optional streaming MATMUL

The 2027-01-01 amendment assigns the previously illegal MATMUL combination
`src2_buf=3` and `sreg=12` to [MATMUL.S](isa_spec.md#streaming-matmul).
The engine multiplies one INT8 activation row by contiguous INT8 weights
from DRAM at R0. It overwrites one INT32 result row and reserves DMA and
systolic resources until completion. The compiler and RTL default to off.

### Single-row decoder operations

The 2026-12-29 amendment adds [RMSNORM, ROPE and SWIGLU](isa_spec.md#single-row-decoder-operations).
Opcode `0x1B` uses the previously illegal first buffer ID `3` together with
selectors `13..15`. These operations process one FP16 row of 16 to 1,024
elements with FP32 arithmetic. They share the SFU synchronization bit.
All existing GELU words retain their meaning.

### Transposed LOAD

The DMA transpose amendment assigns M-type `cols_log2[6:3]` and
`transpose[0]`. A transposed LOAD reads contiguous INT8 `(R,C)` data and writes
`(C,R)` to SRAM, with `C = 16 << cols_log2`. Existing plain transfers encode
both fields as zero.

### INT4 research extension

Python assigns `CONFIG_TILE[28]` to `weight_int4` and implements packing plus
golden execution for ordinary MATMUL. Hardware-target bundles must leave it
zero. The array ignores this bit. MATMUL.V, MATMUL.S and the decoder row operations reject it.

## Conformance policy

### Golden-model pin

The authoritative content hash of
`software/taccel/golden_model/simulator.py` is:

```text
4c18fe4a89a2ff1e1d940a4ea8be4b595bdad0ae
```

`software/tests/test_compare_rtl_golden.py::test_frozen_golden_sha_pin`
recomputes the Git blob hash and fails on drift. A simulator edit requires:

1. a dated amendment to this record;
2. an intentional pin update;
3. generation-2 fixture regeneration;
4. a report of whether raw fixture payloads changed.

The 2026-09 retired-op cleanup changed the simulator blob but regenerated all
ten generation-2 cases with zero raw payload drift.

### Tiny-model conformance

The tiny frozen decoder is the byte-exact RTL-versus-golden gate. The active
tests are:

- `software/tests/test_compare_rtl_golden.py`;
- `software/tests/test_batched_decode.py`;
- `software/tests/test_multi_token_prefill.py` (in the required profile since
  2026-12-28);
- generation-2 vectors under `rtl/verilator/fixtures/gen2/`.

The default tiny fixture is kept as it is. Its generator default
(`weight_scale=0.0`) makes every attention and MLP weight zero, so on that
fixture the gate compares zeros at every QK^T, MLP and GELU node: it
establishes sequencing, capture and KV threading, not attention or MLP
arithmetic. Since 2026-12-28 (`c9b22a7`) the mandatory co-simulation
therefore also runs the same decoder architecture with seeded random
non-zero weights (scales 0.02 and 0.2) and with weights trained locally
inside the test session. Those legs use the same per-op bands and require
bit-equal logits, and they first check that the compared golden activations
are not zeros. Locally trained weights are not bit-reproducible between
machines, so they are not a frozen fixture and no hash of them is pinned.
The generated SFU and MATMUL vector gates (`test_sfu_vectors`,
`test_systolic_vectors`) are RTL-versus-golden gates as well; they are
generated at run time and are not frozen fixtures.

### GPT-2 124M conformance

Whole-program byte matching is not meaningful after the first FP16 non-finite
boundary in the large model. Large-model sign-off therefore uses:

- deterministic RTL-versus-RTL logits hashes for schedule/overlap changes;
- argmax and logits metrics;
- perplexity against the named preset and dataset window.

A report must name the checkpoint, preset, token window, context, RTL mode,
clock assumption, and DRAM model.

### Approximation bands

The synthesizable SFU uses deterministic FP32 primitives and FP16 storage.
Primitive and end-to-end gates establish operation-specific tolerances rather
than requiring every internal FP32 intermediate to match a host math library
bit-for-bit. Pipelined variants must be bit-identical to their combinational
parent where their test states that contract.

Current primitive gates cover divide, square root, `fp32_exp_p18`, and
`fp32_gelu_p33`. The active generation-2 fixture cases cover dequant,
dequant-scaled, VADD, LayerNorm, GELU, masked softmax, quantization, and
MAX_ABS reduction.

## Implementation status

The original RTL reconciliation work is complete:

- all eight normative generation-2 opcodes decode and execute in W8A16 mode;
- mode-1 SFU/helper paths elaborate without DPI imports. Correction of
  2026-12-28: that says the design parses, not that it computes. The
  synthesis flows define `SFU_SYNTH_NO_DPI`, and until `584e33c` no
  simulation did. In that configuration DEQUANT (`0x17`, `0x1E`) dequantized
  zeros and the scale registers were read as raw FP16 bits, so every earlier
  mode-1 pass was obtained on a variant that synthesis does not build. Since
  `584e33c` the mode-1 program runners and `test_sfu_helper_synth` are
  simulated with the define;
- full shared-core `sv2v + yosys` elaboration was green when last run, which
  was before `584e33c`. It has not been re-run on the changed SFU;
- the long exponential, GELU, scale divide, dequant, and LayerNorm chains have
  been pipelined;
- tiny RTL-versus-golden conformance and batched decode gates are active, and
  since 2026-12-28 they also run on non-zero weights (see
  [Tiny-model conformance](#tiny-model-conformance)).

Remaining work is not a generation-freeze blocker:

- full-chip physical timing and SRAM/IO integration, including the DEQUANT
  capture path that `584e33c` added, which has had no timing analysis;
- the `0x1C` software/RTL scope decision;
- the INT4 hardware-scope decision;
- optional large-model and board/tape-out closure.

## Revision log

| Date | Revision |
|---|---|
| 2026-05-15 | Generation-2 decision locked, including dynamic-scale opcodes `0x1E` and `0x1F` |
| 2026-05-16 | Operation-specific conformance/ULP policy recorded |
| 2026-05-17 | Non-finite QUANT behavior made explicit |
| 2026-05-19 | Logits-level large-model metric accepted; freeze dependencies committed |
| 2026-05-23 | Six generation-1 SFU opcodes made illegal in RTL; helper opcodes retained |
| 2026-05-24 | INT4 software/golden extension added outside the normative RTL target |
| 2026-07-08 | INT4 tile metadata reflected in the golden simulator pin |
| 2026-07-10 | `m_exact` and transposed-LOAD amendments landed |
| 2026-07-21..25 | Long SFU/helper paths pipelined without changing numerical outputs |
| 2026-09-03 | Retired generation-1 Python execution and obsolete verification paths removed; golden pin updated with zero generation-2 payload drift |
| 2026-12-28 | RTL: HALT waits for every engine. It retires, and `done` rises, only when the DMA, systolic, SFU and helper engines are idle; a fault from an engine still running is reported instead of `done` (`0199214`). Encodings and the golden model are unchanged; the golden model executes sequentially and already had this meaning |
| 2026-12-28 | RTL: MATMUL operand-buffer placements and transposed-LOAD geometries that the datapath cannot execute fault with `FAULT_UNSUPPORTED_OP` instead of running wrongly (`ffb3e1a`; tables in `isa_spec.md`). The golden model is unchanged: it still executes the rejected forms, except an ACCUM operand and a transfer that is not whole matrix rows, which it refuses with `ValueError`. The compiler emits none of them |
| 2026-12-28 | RTL: the six retired generation-1 SFU opcodes fault with `FAULT_ILLEGAL_OP` as specified; they had reported `FAULT_BAD_BUF` (`a3252ca`) |
| 2026-12-28 | RTL: as-synthesized SFU corrected (`584e33c`). With `SFU_SYNTH_NO_DPI` DEQUANT did not capture ACCUM and the scale registers were read as raw FP16 bits. Same commit: a -0.0, infinite or NaN scale register is decoded exactly, and INT32 to FP32 at the DEQUANT capture rounds to nearest-even. The golden model, its pin and every band are unchanged; no frozen fixture changed |
| 2026-12-28 | Verification of the four entries above: the Verilator and co-simulation gates recorded in `docs/project_status.md`. The synthesis gates of change-procedure step 7 were not run for any of them |
| 2026-12-29 | Added optional MATMUL.V and updated six dependency hashes. The simulator blob remains `cc1bc64f34bf7b5a53a5760bcd500dca10cb8080`. An isolated regeneration of all ten generation-2 cases reproduced all 44 raw payloads byte for byte. Only the generating commit in each regenerated metadata file differed. The original fixture pins remain in force. |
| 2026-12-29 | Added dispatch for RMSNORM, ROPE and SWIGLU. The simulator blob changed to `4c18fe4a89a2ff1e1d940a4ea8be4b595bdad0ae`. Isolated regeneration of all ten original cases matched all 44 raw payloads. Only the generating commit in the metadata changed. The original fixture pins remain in force. |
| 2027-01-01 | Added optional MATMUL.S and updated six dependency hashes. The simulator blob remains `4c18fe4a89a2ff1e1d940a4ea8be4b595bdad0ae`. Isolated regeneration of ten cases reproduced all 44 raw files. Only the generating commit in the metadata changed. The original fixture pins remain in force. |

## Change procedure

Any future opcode or field change must:

1. update this record and [`isa_spec.md`](isa_spec.md);
2. update Python opcode, instruction, and codec definitions;
3. update RTL package, decode, control, and implementing engine;
4. add positive, boundary, reserved-field, and fault tests;
5. regenerate frozen fixtures;
6. review the golden hash;
7. run software, Verilator, co-simulation, and synthesis gates.

## References

- Current field and support matrix: [`isa_spec.md`](isa_spec.md)
- Current project status: [`../../docs/project_status.md`](../../docs/project_status.md)
- Python ISA: `software/taccel/isa/`
- RTL ISA constants: `rtl/common/src/include/taccel_pkg.sv`
- RTL legality: `rtl/common/src/decode_unit.sv`
- Golden pin test: `software/tests/test_compare_rtl_golden.py`
- Fixture generator: `software/tools/gen_gen2_fixtures.py`
