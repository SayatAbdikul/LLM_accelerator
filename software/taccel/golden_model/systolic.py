"""Bit-accurate INT8 16×16 systolic array matmul model.

Arithmetic
----------
Each 16×16 tile computes: C[i][j] += Σ_k A[i][k] * B[k][j]
where A, B are INT8 and C is INT32.  Partial products are 16 bits;
the running sum is accumulated into 32 bits.

Overflow
--------
INT32 accumulator range is ±2,147,483,647.  Maximum possible accumulator
magnitude for a single MATMUL is M × K × 127² ≈ M × K × 16,129.
For the DeiT-tiny workload: max(M×K) = 208 × 192 = 39,936, giving
max |acc| ≈ 644 M, which fits in INT32.  However, if the compiler
generates a MATMUL with M × K > ~133,000 (e.g. M=1024, K=1024), the
accumulator wraps silently.  The compiler is responsible for tiling to
avoid this.  RTL may optionally implement saturating accumulators.

Cycle model
-----------
Ordinary MATMUL uses 16 cycles per 16×16 tile in this functional model.
MATMUL.V models the vector engine's busy cycles for a resident query and keys.
"""
import numpy as np
from . import memory
from ..isa.opcodes import (MATMUL_STREAM_MAX_BYTES, MATMUL_STREAM_MAX_N,
                           MATMUL_VECTOR_MAX_KEYS, MATMUL_VECTOR_WIDTHS)

TILE = 16
CYCLE_COST = 16  # cycles per 16x16 tile


def execute_matmul(state, insn):
    """Execute MATMUL instruction.

    Performs tiled matmul using CONFIG_TILE dimensions.
    src1 = activations (INT8), src2 = weights (INT8), dst = ACCUM (INT32).

    flags[0] = 0: dst = src1 @ src2       (overwrite)
    flags[0] = 1: dst += src1 @ src2      (accumulate)
    vector=True:  dst[0] = src1[0] @ src2.T (overwrite one row only)
    """
    from .simulator import ConfigError

    if state.tile_config is None:
        raise ConfigError("CONFIG_TILE not set")

    # Tile config: encoded as 0-based, so M_tiles = M+1, etc.
    m_tiles = state.tile_config[0] + 1
    n_tiles = state.tile_config[1] + 1
    k_tiles = state.tile_config[2] + 1
    # W4A16 plan Phase 2 (2026-05-24): tile_config[3] (if present) is the
    # `weight_int4` flag from CONFIG_TILE bit [28]. Default False keeps
    # the INT8 weight read path unchanged for all W8 bundles.
    weight_int4 = bool(state.tile_config[3]) if len(state.tile_config) > 3 else False

    M = m_tiles * TILE
    N = n_tiles * TILE
    K = k_tiles * TILE

    if insn.stream:
        # Read directly from the relocated, contiguous [K,N] INT8 image.
        exact = state.tile_config[4] if len(state.tile_config) > 4 else 0
        base = int(state.addr_regs[0])
        if (M != TILE or exact != 1 or weight_int4 or N > MATMUL_STREAM_MAX_N
                or K * N > MATMUL_STREAM_MAX_BYTES or base % TILE):
            raise ConfigError("MATMUL.S requires one row, aligned R0 and a supported INT8 tile")
        memory._check_sram_bounds(insn.src1_buf, insn.src1_off, k_tiles)
        memory._check_sram_bounds(insn.dst_buf, insn.dst_off, N // 4)
        if base + K * N > len(state.dram):
            raise memory.DRAMAccessError(base + K * N)
        x = memory.read_int8_tile(state, insn.src1_buf, insn.src1_off, 1, K)
        w = np.frombuffer(state.dram, dtype=np.int8, count=K*N, offset=base).reshape(K, N)
        memory.write_int32_tile(state, insn.dst_buf, insn.dst_off, x.astype(np.int32) @ w.astype(np.int32))
        # Ideal read beats + pipeline flush and drain. Bus stalls require RTL.
        state.cycle_count += K * n_tiles + 3 + N // 4
        return

    if insn.vector:
        m_exact = state.tile_config[4] if len(state.tile_config) > 4 else 0
        if (M != TILE or m_exact != 1 or not TILE <= N <= MATMUL_VECTOR_MAX_KEYS
                or K not in MATMUL_VECTOR_WIDTHS or weight_int4):
            raise ConfigError(
                f"MATMUL.V requires one query, {TILE}..{MATMUL_VECTOR_MAX_KEYS} keys "
                f"and INT8 width in {MATMUL_VECTOR_WIDTHS}"
            )
        # Validate every span before the first access. The result can sit
        # at the very end of ACCUM, without room for 15 padding rows.
        memory._check_sram_bounds(insn.src1_buf, insn.src1_off, k_tiles)
        memory._check_sram_bounds(insn.src2_buf, insn.src2_off, N * k_tiles)
        memory._check_sram_bounds(insn.dst_buf, insn.dst_off, N // 4)
        query = memory.read_int8_tile(state, insn.src1_buf, insn.src1_off, 1, K)
        keys = memory.read_int8_tile(state, insn.src2_buf, insn.src2_off, N, K)
        scores = query.astype(np.int32) @ keys.astype(np.int32).T
        memory.write_int32_tile(state, insn.dst_buf, insn.dst_off, scores)
        # Per 16 keys: 3 setup, K feed, 5 flush, 5 prepare/write.
        state.cycle_count += n_tiles * (K + 13)
        return

    accumulate = bool(insn.flags & 1)

    # Read source tiles. src2 (weights) is INT8 by default; if the current
    # tile config has weight_int4, src2 is read as packed nibbles and
    # unpacked to INT8 [-8,+7]. The INT32 matmul arithmetic below is
    # bit-identical either way (the unpacked INT4 values fit in INT8 with
    # sign extension).
    src1 = memory.read_int8_tile(state, insn.src1_buf, insn.src1_off, M, K)
    if weight_int4:
        src2 = memory.read_int4_tile(state, insn.src2_buf, insn.src2_off, K, N)
    else:
        src2 = memory.read_int8_tile(state, insn.src2_buf, insn.src2_off, K, N)

    # Read existing accumulator if accumulating
    if accumulate:
        dst = memory.read_int32_tile(state, insn.dst_buf, insn.dst_off, M, N)
    else:
        dst = np.zeros((M, N), dtype=np.int32)

    # Vectorized matmul: same INT8→INT32 arithmetic, runs in NumPy C backend
    dst += np.matmul(src1.astype(np.int32), src2.astype(np.int32))

    # Write result
    memory.write_int32_tile(state, insn.dst_buf, insn.dst_off, dst)
    state.cycle_count += m_tiles * n_tiles * k_tiles * CYCLE_COST
