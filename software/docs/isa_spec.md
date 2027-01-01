# TACCEL ISA specification

**Revision:** 2026-12-29
**Applies to:** the Python and RTL tree with MATMUL.V, MATMUL.S and the single-row decoder operations
**Instruction width:** 64 bits, serialized big-endian

This is the current implementation reference. The older
[generation-freeze document](isa_generation_freeze.md) records why generation
2 was selected and how the contract was amended.

## Architecture

TACCEL has an in-order control plane and four execution resources:

| Resource | Role | Scheduling |
|---|---|---|
| DMA | DRAM/SRAM LOAD and STORE, transposed LOAD | Asynchronous; synchronized with `SYNC[0]` |
| Systolic | 16×16 INT8 matrix multiply or one query against token-major keys | Asynchronous with `SYNC[1]` |
| SFU | W8A16 dequant, quant, residual, LayerNorm, GELU, causal softmax, RMSNorm, RoPE and SwiGLU | Asynchronous with `SYNC[2]` |
| Helper | BUF_COPY and retained generation-1 integer helpers | Blocking in the current control path |

The scheduler permits DMA to overlap ordinary array work and allows disjoint
WBUF loads during vector MATMUL. SFU and helper operations each run alone.

### Architectural storage

| Buffer | ID | Capacity | Physical row | Current use |
|---|---:|---:|---:|---|
| ABUF | `0b00` | 128 KiB | 16 bytes | INT8 or FP16/FP32 bytes selected by instruction contract |
| WBUF | `0b01` | 256 KiB | 16 bytes | INT8 weights, packed metadata/parameters |
| ACCUM | `0b10` | 64 KiB | 16 bytes | Four little-endian INT32 values per row |
| Reserved | `0b11` | — | — | Illegal buffer fault outside MATMUL.V, MATMUL.S and decoder row encodings |

All SRAM offsets and transfer lengths are expressed in 16-byte units. DRAM
addresses are byte addresses formed from one of four 56-bit address registers
plus `dram_off × 16`.

Other persistent state:

- 16 FP16 scale registers, `S0..S15`;
- four 56-bit DRAM address registers, `R0..R3`;
- `CONFIG_TILE` geometry;
- `CONFIG_ATTN` causal-mask context.

## Opcode matrix

The opcode field is instruction bits `[63:59]`.

| Hex | Name | Format | Python codec/golden | RTL | Purpose |
|---:|---|---|---|---|---|
| 00 | NOP | S | Yes | Yes | No operation |
| 01 | HALT | S | Yes | Yes | Stop execution once every engine is idle |
| 02 | SYNC | S | Yes | Yes | Wait for selected asynchronous resources |
| 03 | CONFIG_TILE | C | Yes | Yes, except `weight_int4` | Set tiled dimensions and optional exact SFU row count |
| 04 | SET_SCALE | S | Yes | Immediate mode only | Write one scale register |
| 05 | SET_ADDR_LO | A | Yes | Yes | Write address bits `[27:0]` |
| 06 | SET_ADDR_HI | A | Yes | Yes | Write address bits `[55:28]` |
| 07 | LOAD | M | Yes | Yes | DRAM to SRAM; optional INT8 transpose |
| 08 | STORE | M | Yes | Yes | SRAM to DRAM; transpose fields must be zero |
| 09 | BUF_COPY | B | Yes | Yes | Blocking copy or matrix transpose between SRAM buffers |
| 0A | MATMUL | R | Yes | Yes | INT8×INT8 tiled matrix multiply or optional MATMUL.V / MATMUL.S into INT32 |
| 0B | REQUANT | R | Yes | Yes | Retained scalar requant helper |
| 0C | SCALE_MUL | R | Yes | Yes | Retained integer/scale helper |
| 0D | VADD | R | Yes | Yes | Retained INT8 vector add helper |
| 0E | SOFTMAX | — | Retired | Illegal | Retired generation-1 SFU |
| 0F | LAYERNORM | — | Retired | Illegal | Retired generation-1 SFU |
| 10 | GELU | — | Retired | Illegal | Retired generation-1 SFU |
| 11 | REQUANT_PC | R | Yes | Yes | Per-channel requant helper |
| 12 | SOFTMAX_ATTNV | — | Retired | Illegal | Retired fused generation-1 SFU |
| 13 | DEQUANT_ADD | R | Yes | Yes | Retained dequantized residual helper |
| 14 | CONFIG_ATTN | ATTN | Yes | Yes | Set persistent causal/valid-length context |
| 15 | MASKED_SOFTMAX | — | Retired | Illegal | Retired generation-1 SFU |
| 16 | MASKED_SOFTMAX_ATTNV | — | Retired | Illegal | Retired fused generation-1 SFU |
| 17 | DEQUANT_ACCUM_FP32 | R | Yes | W8A16 only | INT32 ACCUM to FP16/FP32 activation storage |
| 18 | QUANT_FP32_INT8 | R | Yes | W8A16 only | FP16/FP32 activation storage to INT8 |
| 19 | VADD_FP32 | R | Yes | W8A16 only | Elementwise residual add with FP32 internal sum |
| 1A | LAYERNORM_FP32 | R | Yes | W8A16 only | LayerNorm with FP32 internals |
| 1B | GELU_FP32 | R | Yes | W8A16 only | GELU or [single-row decoder operations](#single-row-decoder-operations) |
| 1C | SOFTMAX_FP32 | R | Yes | Illegal | Noncausal softmax; no supported RTL consumer |
| 1D | MASKED_SOFTMAX_FP32 | R | Yes | W8A16 only | Causal softmax using `CONFIG_ATTN` |
| 1E | DEQUANT_ACCUM_FP32_SCALED | R | Yes | W8A16 only | Per-channel dequant × activation scale + optional folded bias |
| 1F | MAX_ABS_REDUCE_FP32 | R | Yes | W8A16 only | Derive quant/dequant scale pair from maximum magnitude |

“W8A16 only” means RTL requires R-type `flags[0]=1`. Python also models
`flags[0]=0` as the older FP32-storage/W8A32 form, but RTL reports
`FAULT_UNSUPPORTED_OP` for it.

The six retired opcode names remain in the Python and RTL enums solely to
preserve numeric allocation and produce clear diagnostics. They have no
instruction classes or assembler mnemonics.

## Instruction formats

Bit 63 is the most significant bit. Unlisted payload bits should be encoded
zero unless explicitly noted.

### R-type

Used by MATMUL, retained helper operations, and generation-2 operations.

```text
[63:59] opcode
[58:57] src1_buf
[56:41] src1_off
[40:39] src2_buf
[38:23] src2_off
[22:21] dst_buf
[20:5]  dst_off
[4:1]   sreg
[0]     flags
```

`flags[0]` is opcode-specific:

- MATMUL: `0` clears/restarts the destination accumulation, `1` accumulates
  with existing ACCUM data.
- Generation-2 `0x17..0x1F`: `0` selects FP32 activation storage in Python;
  `1` selects FP16 activation storage and is the only RTL-supported mode.
  The single-row decoder operations require `1` in both implementations.
- Retained helper operations: encode zero unless a helper's implementation
  explicitly defines otherwise.

Offsets are validated against each selected buffer's capacity before Python
encoding. RTL rejects buffer ID `0b11` outside the paired field encodings
of [MATMUL.V](#vector-matmul), [MATMUL.S](#streaming-matmul) and the
[single-row decoder operations](#single-row-decoder-operations).

### M-type

Used by LOAD and STORE.

```text
[63:59] opcode
[58:57] buf_id
[56:41] sram_off
[40:25] xfer_len
[24:23] addr_reg
[22:7]  dram_off
[6:3]   cols_log2
[2:1]   reserved
[0]     transpose
```

Effective DRAM address:

```text
addr_regs[addr_reg] + 16 * dram_off
```

`xfer_len` is the number of 16-byte units. The DMA validates the complete
transfer range before performing it.

For a transposed LOAD (`transpose=1`), DRAM contains a contiguous INT8 matrix
`(R, C)` and SRAM receives `(C, R)`, where `C = 16 << cols_log2`. The transfer
size must match the geometry (next section). Transpose is ignored for STORE in
RTL and should always be encoded zero for STORE; `cols_log2` is ignored when
`transpose=0`. Bits `[2:1]` are currently ignored by Python and RTL decoders;
canonical encoders leave them zero.

#### Transposed LOAD geometry

The transfer holds `R = 16 * xfer_len / C` matrix rows. RTL transposes one
stripe of 16 matrix rows at a time (`16 << cols_log2` transfer units, which is
`C` units) through a 16×64-byte stripe buffer, so it executes fewer geometries
than the golden model:

| Transposed LOAD | Python golden model | RTL |
|---|---|---|
| `xfer_len = 0` | No-op | No-op |
| `cols_log2 <= 2` (`C` = 16, 32, 64) and `xfer_len` a non-zero multiple of `16 << cols_log2` (`R` a multiple of 16) | Executes | Executes, same result |
| `xfer_len` a multiple of `1 << cols_log2` but not of `16 << cols_log2` (`R` not a multiple of 16) | Executes | `FAULT_UNSUPPORTED_OP` |
| `cols_log2 >= 3` (`C` ≥ 128), any non-zero `xfer_len` | Executes when `xfer_len` is a multiple of `1 << cols_log2` | `FAULT_UNSUPPORTED_OP` |
| `xfer_len` not a multiple of `1 << cols_log2` (not whole matrix rows) | `ValueError` | `FAULT_UNSUPPORTED_OP` |

RTL applies the range checks first (`FAULT_DRAM_OOB`, then `FAULT_SRAM_OOB`,
both over the plain `xfer_len`-unit ranges), then the zero-length no-op, then
the geometry check. A rejected transposed LOAD faults when it is dispatched:
it issues no DRAM read and writes no SRAM row. The compiler emits transposed
LOADs only for K-cache materialization, as whole stripes with `C = d_head` ≤ 64.

### B-type

Used by BUF_COPY.

```text
[63:59] opcode
[58:57] src_buf
[56:41] src_off
[40:39] dst_buf
[38:23] dst_off
[22:7]  length
[6:1]   src_rows
[0]     transpose
```

With `transpose=0`, `length` 16-byte units are copied linearly. With
`transpose=1`, the source is interpreted as a byte matrix with
`src_rows × 16` rows and a column count derived from the total byte length,
then transposed to the destination.

### A-type

Used by SET_ADDR_LO and SET_ADDR_HI.

```text
[63:59] opcode
[58:57] addr_reg
[56:29] imm28
[28:0]  reserved
```

The low and high instructions update their respective half without changing
the other half. Compiler-generated address pairs are adjacent and relocation
code validates both opcodes and register IDs before patching.

### C-type

Used by CONFIG_TILE.

```text
[63:59] opcode
[58:49] M
[48:39] N
[38:29] K
[28]    weight_int4
[27:16] m_exact
[15:0]  reserved
```

`M`, `N`, and `K` are zero-based tile counts; the physical tiled dimensions
are `(field + 1) × 16`.

`m_exact` controls the SFU row walk:

- `0`: use the padded row count `(M + 1) × 16`;
- nonzero: process exactly `m_exact` rows.

Ordinary array MATMUL and helper operations use the padded tile count.
MATMUL.V, MATMUL.S and the single-row decoder operations require `m_exact=1`.

`weight_int4=1` tells Python bundle/golden code to interpret packed WBUF
weights as signed INT4 nibbles for ordinary MATMUL. The array hardware ignores
bit 28 and uses INT8 weights. MATMUL.V, MATMUL.S and the single-row decoder operations
reject this bit in both Python and RTL.
Keep it zero for hardware targets.

Bits `[15:0]` are currently ignored rather than fault-checked; canonical
encoders leave them zero.

### ATTN-type

Used by CONFIG_ATTN.

```text
[63:59] opcode
[58:47] query_row_base
[46:35] valid_kv_len
[34:33] mode
[32:0]  reserved, must be zero
```

The context persists until another CONFIG_ATTN or reset.

Mode bits are predicates applied to candidate key column `c` for query row
`r`:

- bit 1: causal predicate
  `c <= query_row_base + r`;
- bit 0: valid-length predicate
  `c < valid_kv_len`.

Thus `01` is valid-length-only, `10` is pure causal, `11` combines both, and
`00` is invalid. `valid_kv_len` must be nonzero. Mode `10` requires the
configured key width to equal `valid_kv_len`; modes `01` and `11` require the
key width to be at least `valid_kv_len`.

CONFIG_TILE must already be valid. Reserved bits `[32:0]` are checked by both
Python and RTL.

### S-type

NOP and HALT have no payload.

SET_SCALE:

```text
[63:59] opcode
[58:55] sreg
[54:53] src_mode
[52:37] imm16
[36:0]  reserved
```

`src_mode=0` stores the raw FP16 bit pattern in `imm16`. Python can load a
scale from a buffer for modes `1..3`; RTL supports immediate mode only and
reports `FAULT_UNSUPPORTED_OP` otherwise.

SYNC:

```text
[63:59] opcode
[58:56] resource_mask
[55:0]  reserved
```

Resource bits:

| Bit | Resource |
|---:|---|
| 0 | DMA |
| 1 | Systolic |
| 2 | SFU |

The helper engine is blocking and has no separate SYNC bit.

HALT is an implicit full barrier: it behaves as if preceded by a SYNC of every
resource. In RTL it retires, and `done` rises, only when the DMA, systolic,
SFU, and helper engines are all idle, so `done` means that every side effect of
the program is complete, as it is when the Python simulator halts. If an engine
that was still running when HALT was issued faults, the run ends in the fault
state instead (`fault=1`, `done=0`) and HALT does not retire. `done` and
`fault` are mutually exclusive. With every engine already idle, HALT costs no
extra cycle.

## Compute contracts

### MATMUL

CONFIG_TILE supplies padded `M×N×K` geometry. Inputs are INT8, the product and
accumulation path are INT32, and output resides in ACCUM. The default chained
array has 16×16 processing elements.

#### MATMUL operand buffers

`src1` (the `M×K` operand) and `src2` (the `K×N` operand) are INT8 rows in
ABUF or WBUF, and `dst` is ACCUM. The golden model accepts more placements
than the RTL datapath can execute. RTL checks the three buffer IDs when the
MATMUL is issued and reports `FAULT_UNSUPPORTED_OP` for a placement it does not
execute; such a MATMUL is not dispatched and reads and writes nothing.

| src1 | src2 | dst | Python golden model | RTL |
|---|---|---|---|---|
| ABUF | WBUF | ACCUM | Executes | Executes (the only form the compiler emits) |
| ABUF | ABUF | ACCUM | Executes | Executes |
| WBUF | ABUF | ACCUM | Executes | Executes |
| WBUF | WBUF | ACCUM | Executes | Executes with one K tile (CONFIG_TILE `K = 1`); `FAULT_UNSUPPORTED_OP` with more |
| ABUF or WBUF | ABUF or WBUF | ABUF or WBUF | Executes (the INT32 result bytes land in the INT8 buffer) | `FAULT_UNSUPPORTED_OP` |
| ACCUM as `src1` or `src2` | | any | `ValueError` | `FAULT_UNSUPPORTED_OP` |

Why RTL rejects them: WBUF has a single read port for the systolic engine.
`src2` in WBUF streams through it for a whole K tile while the next K tile of
`src1` is prefetched, so with both operands in WBUF and more than one K tile
the two reads meet and `src1` receives `src2` rows. The result is drained one
output tile at a time, so a destination whose rows overlap an operand would
overwrite rows that later output tiles still read (the golden model reads
both operands completely before it writes). RTL does not compare row ranges,
and ACCUM is the only destination with a consumer and a verification gate, so
every destination outside ACCUM is rejected, including placements that
overlap no operand row and for which the datapath would produce the golden
model's bytes. ACCUM holds INT32 results, not INT8 operands.

Operand spans in the same buffer may overlap or coincide. `FAULT_NO_CONFIG`
(no CONFIG_TILE yet) takes precedence over this check, and buffer ID `0b11`
in any operand field of ordinary MATMUL is `FAULT_BAD_BUF`.

#### Vector MATMUL

The assembly mnemonic `MATMUL.V` selects the 16-lane vector engine for one query.
It uses the MATMUL opcode with **both** `src2_buf=0b11` and `sreg=15` on the wire.
This pair selects WBUF without reading a scale register. S15 alone retains
ordinary MATMUL behavior. Older decoders reject the pair as an illegal buffer.
The Python form uses `MatmulInsn(..., vector=True)` with logical `src2_buf=BUF_WBUF`,
`sreg=0` and `flags=0`.

For 512 keys and a query width of 64, use the following program after loading
the operands. Assembly uses one-based tile counts. The encoded fields and the
Python instruction object use zero-based counts.

```text
CONFIG_TILE M=1, N=32, K=4, m_exact=1
MATMUL.V ABUF[0], WBUF[0], ACCUM[0]
SYNC 0b010
```

The encoded fields must satisfy `M=0`, `N=0..59`, `K=0, 1 or 3`, `m_exact=1`
and `weight_int4=0`. Let `T = 16 × (N+1)` and `D = 16 × (K+1)`.

| Operand | Layout at the specified offset | Length in 16-byte units |
|---|---|---:|
| ABUF | One query of D signed INT8 values | D / 16 |
| WBUF | T keys of D signed INT8 values each, in token order | T × D / 16 |
| ACCUM | One row of T signed INT32 dot products | T / 4 |

For each key, multiply corresponding query and key values and sum the products.
Overwrite only the specified output range. All other bytes retain their prior
values, including the next 15 rows of a padded allocation. The engine computes
all T scores. The producer must supply any key padding and the downstream
softmax must mask invalid positions. This instruction never applies a mask.

The vector engine shares the array's dispatch and SYNC resource. Vector launch
waits for DMA to finish. With `SYS_DMA_OVERLAP=1`, a later non-transposed LOAD
can run during vector execution if its nonempty WBUF destination is in bounds
and does not intersect the active key range. The controller saves the entire
key range at dispatch. Later CONFIG_TILE instructions cannot change it.
All other transfers wait for the vector operation to finish. Use both DMA and
systolic SYNC bits before reusing either slot. With `SYS_DMA_OVERLAP=0`,
transfers and vector execution always run separately.

An absent tile configuration gives `FAULT_NO_CONFIG`. A reserved buffer outside
the escape gives `FAULT_BAD_BUF`. A disabled engine, invalid shape, unsupported
buffer placement, accumulation flag or overrun of any operand span gives
`FAULT_UNSUPPORTED_OP` before dispatch. Recompile for the array on targets
without vector support.

#### Streaming MATMUL

`MATMUL.S` computes a single INT8 activation row times an INT8 weight
matrix in DRAM. Enable it with `STREAM_GEMV_ENABLE=1`. This option is
independent of `GEMV_ENABLE`. The wire encoding uses opcode `0x0A`,
`src2_buf=0b11` and `sreg=12` together. S12 alone keeps its old meaning.
The Python form is `MatmulInsn(src1_off=x, dst_buf=BUF_ACCUM, dst_off=y, stream=True)`.
The logical source 2 fields and `sreg` are zero. No scale register is read.

The following example multiplies 768 activations by a 768 × 160 weight
tile at byte address 0x20000. Assembly uses one-based tile counts.

```text
SET_ADDR_LO R0, 0x0020000
SET_ADDR_HI R0, 0
CONFIG_TILE M=1, N=10, K=48, m_exact=1
MATMUL.S ABUF[0], R0, ACCUM[0]
SYNC 0b010
```

The encoded tile requires `M=0`, `m_exact=1`, `weight_int4=0`.
Define D = 16 × (K+1) and C = 16 × (N+1) from the encoded fields.
Require C ≤ 1024 and D × C ≤ 262144 bytes. Both `flags` and
`src2_off` must be zero.

| Location | Format | Span |
|---|---|---:|
| ABUF at src1_off | One row of D signed INT8 values | D / 16 words |
| DRAM at R0 | D rows of C signed INT8 weights, contiguous in row order | D × C bytes |
| ACCUM at dst_off | One row of C signed INT32 sums | C / 4 words |

SRAM words are 16 bytes. R0 holds a 16-byte-aligned byte address.
Each accepted DMA beat contributes to 16 adjacent output channels. The
first input element initializes each sum. The engine overwrites exactly
one result row. WBUF and the rest of ACCUM stay unchanged.

Dispatch waits for DMA and compute to be idle. The engine captures R0 and
the dimensions at dispatch. It reserves both DMA and systolic resources
through the final ACCUM write. Either SYNC bit waits for completion.
The usual DMA page splits and DRAM bounds checks apply.

An absent configuration gives `FAULT_NO_CONFIG`. A disabled engine,
unsupported shape, invalid operand placement, misaligned R0, nonzero
flags or source 2 offset, or SRAM overrun gives `FAULT_UNSUPPORTED_OP`.
An out-of-range DRAM transfer gives `FAULT_DRAM_OOB` before any result
write. Older cores reject the reserved source with `FAULT_BAD_BUF`.

### Retained helpers

The retained helper opcodes exist for compatibility and selected internal
paths:

- REQUANT: ACCUM to INT8 using scale registers;
- REQUANT_PC: per-channel scale table;
- SCALE_MUL: apply scalar scale conversion;
- VADD: saturating INT8 elementwise add;
- DEQUANT_ADD: combine accumulator and skip paths through FP32 primitives and
  requantize;
- BUF_COPY: local linear copy or transpose.

They require valid tile configuration where applicable.

### Generation-2 W8A16 operations

For `flags=1`, ABUF activation elements occupy two bytes (FP16 storage), but
LayerNorm variance, GELU, softmax, and scaling arithmetic use FP32 internals.

- DEQUANT_ACCUM_FP32: `int32 × per-channel scale`, then one FP16 cast.
- QUANT_FP32_INT8: FP16 input promoted to FP32, multiplied by a quant scale,
  rounded/clipped to INT8.
- VADD_FP32: inputs promoted to FP32, added, and stored as FP16.
- LAYERNORM_FP32: FP32 mean/variance with epsilon, gamma, and beta; FP16
  storage at the boundary.
- GELU_FP32: pipelined FP32 approximation and FP16 output.
- MASKED_SOFTMAX_FP32: three-pass causal softmax over the CONFIG_ATTN-visible
  prefix; FP16 storage.
- DEQUANT_ACCUM_FP32_SCALED: in W8A16 mode, `src2` holds `2N` FP16 values:
  `N` per-channel scales followed by `N` biases. It computes
  `int32 × pc_scale × activation_scale + bias` and casts once to FP16.
- MAX_ABS_REDUCE_FP32: clamps the maximum magnitude by epsilon and writes
  `127/max_abs` to `sreg` and `max_abs/127` to `sreg+1`.

The exact approximation bands and freeze rationale are preserved in
[the freeze record](isa_generation_freeze.md).

#### Single-row decoder operations

Opcode `0x1B` with `src1_buf=0b11` uses bits `[4:1]` to select one of
three operations. The logical first operand and destination are in ABUF.
The selector does not read or write a scale register. Ordinary GELU retains
its encoding and behavior, including when these selector values occur with
`src1_buf=0b00`. Older hardware rejects the reserved first buffer.

| Selector | Mnemonic | Python class | Second operand |
|---:|---|---|---|
| 13 | RMSNORM | `RmsNormInsn` | WBUF, D FP16 weights and one extra word |
| 14 | ROPE | `RopeInsn` | WBUF, D/2 FP16 cosines followed by D/2 FP16 sines |
| 15 | SWIGLU | `SwiGluInsn` | ABUF, D FP16 elements from the up projection |

The encoded tile fields must be `M=0`, `K=0`, `N=0..63`, `m_exact=1`
and `weight_int4=0`. Set `flags=1`. The width D is `16 × (N+1)`.
The first input and output each span D/8 words of 16 bytes. The destination
must be disjoint from both inputs. These operations share the SFU slot and
the SFU synchronization bit. For example, this program fragment rotates one
64-element query using a preloaded table for the current position.

```text
CONFIG_TILE M=1, N=4, K=1, m_exact=1
ROPE ABUF[0], WBUF[0], ABUF[8]
SYNC 0b100
```

The SFU promotes FP16 inputs to FP32. Each primitive rounds to FP32.
One conversion to FP16 follows the last operation on each output.

- RMSNORM reads epsilon from the first four little-endian bytes of the extra
  word after the weights. The remaining bytes are ignored. Epsilon must be
  positive and finite. Add the squares in element order from positive zero.
  Compute `inv = 1 / sqrt(sum / D + epsilon)` and `(x * inv) * weight`.
- ROPE pairs the first and second halves of the row. For pair `x, y` and
  table entries `c, s`, write `x*c - y*s` and `y*c + x*s` to those halves.
- SWIGLU treats the first operand as the gate. Compute
  `(gate * (1 / (1 + exp(-gate)))) * up` with the hardware exponential.

The SFU checks the complete spans, including the extra RMSNORM word.
Invalid shapes, flags, placements, overlaps or epsilon give
`FAULT_UNSUPPORTED_OP`. A span beyond SRAM gives `FAULT_SRAM_OOB`.
Missing configuration gives `FAULT_NO_CONFIG`. The reserved field outside
the three assigned selectors gives `FAULT_BAD_BUF`.

## Fault behavior

RTL halts in a fault state and exposes a four-bit code:

| Code | Name | Meaning |
|---:|---|---|
| 0 | FAULT_NONE | No fault |
| 1 | FAULT_ILLEGAL_OP | Retired/reserved opcode or malformed encoding |
| 2 | FAULT_DRAM_OOB | DRAM transfer outside modeled range |
| 3 | FAULT_SRAM_OOB | SRAM access outside selected buffer; also a same-cycle, same-buffer Port A / Port S collision (DMA, SFU, or helper against the systolic engine) |
| 4 | FAULT_NO_CONFIG | Required tile or attention context is absent/inconsistent |
| 5 | FAULT_BAD_BUF | Buffer ID `0b11` outside MATMUL.V, MATMUL.S and decoder row encodings |
| 6 | FAULT_UNSUPPORTED_OP | Legal software operation/parameter not implemented in RTL |

Examples of unsupported RTL forms are generation-2 `flags=0`, non-immediate
SET_SCALE, a MATMUL buffer placement outside the executable rows of
[MATMUL operand buffers](#matmul-operand-buffers), and a transposed LOAD
outside the executable rows of
[Transposed LOAD geometry](#transposed-load-geometry). `SOFTMAX_FP32` is
classified as illegal, not unsupported.

Python raises typed/value errors instead of reproducing the exact RTL fault
state, but the legality boundary is kept aligned for supported hardware
programs.

## Program memory layout

`ProgramBinary` stores one instruction stream and optional data/metadata.
`ProgramBundle` stores prefill and decode streams plus a single aligned shared
data region, temporary region, logits region, and KV-cache region. Runtime
relocations patch adjacent SET_ADDR_LO/HI pairs and CONFIG_ATTN words.

Instructions occupy eight bytes in the file image. PCs are instruction
indices, not byte offsets. DRAM symbols and patch values are byte addresses.

## Conformance

The current conformance surfaces are:

- `software/tests/test_isa_encoding.py`;
- `software/tests/test_vector_isa.py`;
- `software/tests/test_modern_isa.py` and `software/tests/test_modern_rows.py`;
- `software/tests/test_assembler.py`;
- `rtl/verilator/test_decode.cpp`;
- `rtl/verilator/test_control.cpp`;
- `rtl/verilator/test_sva_scenarios.cpp` (the fault or clean halt of every
  MATMUL buffer placement and of transposed-LOAD lengths below, at and above
  a stripe) and `rtl/verilator/gen_matmul_vectors.py` (results of every
  executable MATMUL placement);
- generation-2 fixtures under `rtl/verilator/fixtures/gen2/`;
- `software/tests/test_compare_rtl_golden.py`;
- `software/tests/test_batched_decode.py`.

Changes to opcode allocation, field meaning, rounding, or the golden simulator
require a dated amendment to the freeze record, synchronized Python/RTL edits,
fixture regeneration, and explicit review of the golden content hash.
