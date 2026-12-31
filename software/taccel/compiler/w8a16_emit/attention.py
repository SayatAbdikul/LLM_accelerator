"""W8A16 attention matmul lowering: `emit_matmul_qkt_w8a16` (Q @ K^T) and
`emit_matmul_attn_v_w8a16` (softmax · V).

Both differ from the standard matmul path in that re-quantization to INT8
uses **static composite scales** (baked into SET_SCALE immediates via
`_fp16_to_uint16`) rather than the dynamic per-tile MAX_ABS_REDUCE. The
composite is precomputed offline:
  - QKT:    composite_fp16 = q_scale × k_scale × inv_sqrt_d_head
  - attn_v: composite_fp16 = sm_scale × v_scale

DEQUANT_ACCUM_FP32 (the M1 variant without `_SCALED`) then folds the
composite through a single FP16 PC vector (`__qkt_pc_scale` /
`__attn_v_pc_scale`, staged by codegen.py:_layout_weights).

Per-strip CONFIG_ATTN for masked softmax sits between the matmuls; see
codegen.py's INT8 path for the strip-mining contract that this lowering
preserves under W8A16.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...isa.instructions import (
    BufCopyInsn,
    ConfigAttnInsn,
    ConfigTileInsn,
    DequantAccumFp32Insn,
    MatmulInsn,
    QuantFp32Int8Insn,
    SetScaleInsn,
    SyncInsn,
)
from ...isa.opcodes import ABUF_SIZE, ACCUM_SIZE, BUF_ABUF, BUF_ACCUM, BUF_WBUF, WBUF_SIZE
from ..tiler import TILE, pad_dim
from ._common import UNIT, _abuf_alloc_fp32, _fp16_to_uint16, _m_exact_rows

if TYPE_CHECKING:
    from ..codegen import CodeGenerator
    from ..ir import IRNode


def _spill_batched_av_cohort(cg: "CodeGenerator", node: "IRNode",
                            m_pad: int, n_pad: int, key_pad: int) -> bool:
    """Admit an entire delayed-gather cohort before retaining its first tile.

    Short attention windows are real decode workloads too. Retaining one
    padded AV tile per head/stream can exhaust ABUF at the *next* packed QKT,
    before another AV emitter gets a chance to react. Keep the established
    large-window schedule unchanged; for annotated packed-batched graphs,
    require conservative cohort plus workspace headroom in one free span.
    Otherwise use the existing, arithmetic-neutral DRAM spill/reload path.
    """
    if cg.current_node_idx < 0:
        return False
    if key_pad >= 64:
        return True
    if "av_cohort_tiles" not in node.attrs:
        return False
    block = int(node.attrs["block_idx"])
    if block not in cg.batched_av_residency:
        tiles = int(node.attrs["av_cohort_tiles"])
        streams = int(node.attrs.get("av_cohort_streams", 0))
        pack_bytes = int(node.attrs.get("av_cohort_pack_bytes", 0))
        cohort_bytes = tiles * m_pad * n_pad * cg.elem_bytes
        # Sum (rather than max) overlapping/transient phases deliberately:
        # packed Q, three FP score tiles, quantized softmax, a streamed INT8
        # K tile and a gather destination. Already-live Q/residual/input
        # allocations are excluded from the allocator's free-span bound.
        workspace_bytes = (pack_bytes + 3 * m_pad * key_pad * cg.elem_bytes
                           + m_pad * key_pad + key_pad * n_pad
                           + pad_dim(max(streams, 1)) * n_pad * cg.elem_bytes)
        largest_free = cg.mem.abuf.largest_free_bytes
        valid = tiles > 0 and streams > 0 and pack_bytes > 0
        retain = (valid and cohort_bytes <= cg.mem.abuf.capacity // 2
                  and cohort_bytes + workspace_bytes <= largest_free)
        cg.batched_av_residency[block] = not retain
        cg.optimization_events.append({
            "kind": "batched_av_residency", "block": block, "spill": not retain,
            "cohort_bytes": cohort_bytes, "workspace_bound_bytes": workspace_bytes,
            "largest_free_bytes": largest_free,
            "reason": "bounded resident cohort" if retain else "cohort capacity not proven",
        })
    return cg.batched_av_residency[block]


# ---------------------------------------------------------------------------
# M3-A: matmul_qkt W8A32 lowering — Q @ K^T with static composite dequant
# ---------------------------------------------------------------------------


def emit_matmul_qkt_w8a16(cg: "CodeGenerator", node: "IRNode") -> None:
    """W8A32 lowering for `matmul_qkt` (per-head Q @ K^T attention matmul).

    Q and K live in ABUF as FP32 (the per-head Q/K projection matmuls
    that produced them were lowered through `emit_matmul_w8a16`, so
    each already benefits from M2.5-A dynamic activation scaling at
    *its* re-quant boundary). For QKT we re-quantize Q and K to INT8
    using static calibration scales, INT8-matmul, then dequant via the
    M1 `DEQUANT_ACCUM_FP32` op (no _SCALED variant — only one factor
    needed) with a pre-folded composite PC scale:

        wt_scale_pc[j] = q_scale × k_scale × (1/√d_head)    (all j)

    The SCALE_MUL IR node downstream of `matmul_qkt` becomes a no-op
    (the `1/√d_head` factor is already in the QKT epilogue). The
    `softmax` IR node lowers to `MASKED_SOFTMAX_FP32` (or
    `SOFTMAX_FP32`) via the existing M2 dispatch.

    Static QKT scaling is NOT a regression from M2.5-A — the upstream
    Q and K projection matmuls used dynamic scaling for their inputs;
    only the QKT re-quant boundary is static. This matches the
    architecture of the INT8 path's QKT (qkt_in_scale is also static
    there).

    Strip-mining over Q's M dimension matches the INT8 path: 16-row
    Q strips, each producing a (16, N_pad) tile in ACCUM that's
    immediately dequant'd to a (16, N_pad) FP32 strip of the output.

    Scope (M3-A):
      - K padding zeros are NOT emitted in W8A32 mode. The tiny
        fixture has key_len == N_pad so this never matters. Real
        GPT-2 graphs hit the NotImplementedError below until M3-B
        adds the pad-row zero-fill at the right (FP32) byte size.
      - Per-head per-strip CONFIG_ATTN setup (causal masking) is NOT
        emitted by this helper — the MASKED_SOFTMAX_FP32 downstream
        handles its own attention masking via its CONFIG_ATTN context.
        For W8A32 mode the masking happens at softmax-time, not at
        QKT-time, since the FP32 scores tile is mask-able directly.
    """
    head_idx = node.attrs["head_idx"]
    query_len = int(node.attrs.get("query_len", node.output_shape[0]))
    key_len = int(
        node.attrs.get(
            "key_len",
            node.output_shape[1] if len(node.output_shape) > 1 else query_len,
        )
    )
    head_dim = cg.config.d_head
    inv_sqrt_d_head = float(node.attrs.get("scale", head_dim ** -0.5))
    M_pad = pad_dim(query_len)
    N_pad = pad_dim(key_len)
    K_pad = pad_dim(head_dim)
    num_strips = M_pad // TILE
    m_tiles = M_pad // TILE
    n_tiles = N_pad // TILE
    k_tiles = K_pad // TILE

    # Lever A: the decode K input is the kv_load's INT8 tile (store-time
    # quantized with the same static scale this emitter would apply) —
    # no FP16 K copy exists, and Stage 2 + the pad-row zero-fill drop out.
    k_int8_from_cache = bool(node.attrs.get("k_int8_from_cache"))
    vector = k_int8_from_cache and node.inputs[1] in cg.vector_key_loads
    if k_int8_from_cache:
        # Lazy import: emit.kv module-imports w8a16_emit._common, so a
        # module-level import here would be entry-order-circular.
        from ..emit.kv import kv_int8_full_rows

    # FP32 Q (and, on the non-cache path, K) input allocs from the
    # upstream per-head Q/K matmuls.
    q_fp32_alloc = cg.mem.abuf.get(node.inputs[0]) or _abuf_alloc_fp32(
        cg, node.inputs[0], M_pad, K_pad
    )
    if k_int8_from_cache:
        key_buffer = cg.mem.wbuf if vector else cg.mem.abuf
        k_cache_alloc = key_buffer.get(node.inputs[1])
        if k_cache_alloc is None:
            raise KeyError(
                f"Missing {'WBUF' if vector else 'ABUF'} allocation '{node.inputs[1]}' (int8 kv_load) "
                f"for {node.name}"
            )
        # The kv_load pulled pad_dim(key_len) rows from the stream's own
        # zero-initialized cache span; only when the layout window caps
        # that (never at GPT-2 shapes) do the remaining pad rows need an
        # explicit INT8 zero-fill.
        loaded_rows = kv_int8_full_rows(cg, key_len)
        if loaded_rows < N_pad:
            zero_pad_dram = cg._dram_offset_required(
                "__zero_pad__", f"zeroing int8 K padding rows for '{node.name}'"
            )
            cg._emit_dma_load(
                k_cache_alloc.buf_id,
                k_cache_alloc.offset_units + (loaded_rows * K_pad) // UNIT,
                (N_pad - loaded_rows) * K_pad,
                3,
                zero_pad_dram,
            )
            cg._emit(SyncInsn(resource_mask=0b001))
    else:
        k_fp32_alloc = cg.mem.abuf.get(node.inputs[1]) or _abuf_alloc_fp32(
            cg, node.inputs[1], N_pad, K_pad
        )

        # ----- M3-C: zero K's FP32 pad rows before quantization -----
        # If key_len < N_pad, K has padding rows (e.g. seq_len=14 → N_pad=16
        # has 2 padding rows). LN(zero_row) = β (non-zero) propagates into
        # K's padding rows during the per-head K projection, so the FP32 K
        # tile holds β-derived junk there. The downstream masked-softmax-FP32
        # will mask those columns to -∞, but the K-QUANT runs first and
        # would consume that junk; the safer (and matching-INT8) approach is
        # to zero the FP32 pad rows BEFORE quantization so K's INT8 also
        # has zero pad rows. `__zero_pad__` is sized 4× in W8A32 mode (see
        # codegen._layout_weights), so the FP32 byte size fits.
        if N_pad > key_len:
            pad_rows = N_pad - key_len
            k_row_units_fp32 = (K_pad * cg.elem_bytes) // UNIT
            k_pad_units = k_fp32_alloc.offset_units + key_len * k_row_units_fp32
            zero_pad_dram = cg._dram_offset_required(
                "__zero_pad__", f"zeroing K padding rows for '{node.name}'"
            )
            cg._emit_dma_load(
                BUF_ABUF,
                k_pad_units,
                pad_rows * K_pad * cg.elem_bytes,
                3,
                zero_pad_dram,
            )
            cg._emit(SyncInsn(resource_mask=0b001))

    # Static calibration scales for the QKT re-quant boundary.
    DEFAULT_ACT_SCALE = 6.0 / 127.0
    q_scale = float(cg.calibration_scales.get(node.inputs[0], DEFAULT_ACT_SCALE))
    k_scale = float(cg.calibration_scales.get(node.inputs[1], DEFAULT_ACT_SCALE))

    # ----- Stage 1: QUANT_FP32_INT8(Q) into an ABUF scratch -----
    # Lever C: quantize exactly the real query rows; the pad rows of q_int8
    # stay stale ABUF and are consumed only by the systolic MATMUL (junk
    # output rows that the m_exact DEQUANT below then skips) — never reach
    # logits. m_exact=0 (full) whenever query_len fills M_pad (e.g. prefill
    # on a 16-multiple), keeping the CONFIG word byte-identical there.
    cg._emit(ConfigTileInsn(
        M=m_tiles - 1, N=k_tiles - 1, K=0,
        m_exact=_m_exact_rows(query_len, M_pad),
    ))
    sreg_q = cg._alloc_sreg()
    cg._emit(
        SetScaleInsn(
            sreg=sreg_q, src_mode=0,
            imm16=_fp16_to_uint16(1.0 / max(q_scale, 1e-12)),
        )
    )
    q_int8_alloc = cg.mem.abuf.alloc(f"{node.name}__q_int8", M_pad * K_pad)
    cg._emit(
        QuantFp32Int8Insn(
            src1_buf=BUF_ABUF, src1_off=q_fp32_alloc.offset_units,
            src2_buf=BUF_ABUF, src2_off=0,
            dst_buf=BUF_ABUF, dst_off=q_int8_alloc.offset_units,
            sreg=sreg_q,
            flags=cg.fp_precision_flag,
        )
    )
    cg._emit(SyncInsn(resource_mask=0b100))

    # ----- Stage 2: QUANT_FP32_INT8(K) into an ABUF scratch -----
    # Lever A: skipped for cache-int8 K — the kv_load tile IS the INT8 K
    # (bit-identical: same FP16 source bits, same static scale, quantized
    # once at store time).
    if k_int8_from_cache:
        k_int8_off = k_cache_alloc.offset_units
    else:
        cg._emit(ConfigTileInsn(M=n_tiles - 1, N=k_tiles - 1, K=0))
        sreg_k = cg._alloc_sreg()
        cg._emit(
            SetScaleInsn(
                sreg=sreg_k, src_mode=0,
                imm16=_fp16_to_uint16(1.0 / max(k_scale, 1e-12)),
            )
        )
        k_int8_alloc = cg.mem.abuf.alloc(f"{node.name}__k_int8", N_pad * K_pad)
        cg._emit(
            QuantFp32Int8Insn(
                src1_buf=BUF_ABUF, src1_off=k_fp32_alloc.offset_units,
                src2_buf=BUF_ABUF, src2_off=0,
                dst_buf=BUF_ABUF, dst_off=k_int8_alloc.offset_units,
                sreg=sreg_k,
                flags=cg.fp_precision_flag,
            )
        )
        cg._emit(SyncInsn(resource_mask=0b100))
        k_int8_off = k_int8_alloc.offset_units

    # Stage 3. Vector execution consumes the original token-major WBUF load.
    # The array requires the transposed copy of ABUF.
    if vector:
        key_wbuf = k_cache_alloc
    else:
        key_wbuf = cg.mem.wbuf.alloc(f"kt_head{head_idx}_{node.name}", K_pad * N_pad)
        cg._emit(BufCopyInsn(
            src_buf=BUF_ABUF, src_off=k_int8_off,
            dst_buf=BUF_WBUF, dst_off=key_wbuf.offset_units,
            length=(N_pad * K_pad) // UNIT,
            src_rows=N_pad // TILE,
            transpose=1,
        ))
        cg._emit(SyncInsn(resource_mask=0b001))

    # M4-debug: free the FP32 K (k_loaded) and K_int8 ABUF regions now —
    # the K^T is in WBUF for the MATMUL, and K's last_use is this QKT
    # so neither original copy is needed anymore. At GPT-2 decode scale
    # this frees 64 KB (k_loaded) + 16 KB (k_int8) = 80 KB ABUF before
    # the qkt out_alloc, which would otherwise OOM at head 7+ when
    # accumulated attn_v outputs (28 KB+) crowd the buffer.
    # (Cache-int8 path: the only ABUF copy is the kv_load tile itself.)
    #
    # Gated by k_loaded being big enough to matter (≥ 16 KB) so unit
    # tests with seq_len=16/d_head=64 (= 4 KB) keep their allocations
    # alive for post-emit inspection.
    k_size_bytes = N_pad * K_pad * (1 if k_int8_from_cache else cg.elem_bytes)
    if k_size_bytes >= 16 * 1024:
        if not k_int8_from_cache:
            cg.mem.abuf.free(f"{node.name}__k_int8")
        k_in_name = node.inputs[1]
        if cg.last_uses.get(k_in_name, -1) <= cg.current_node_idx:
            if cg.mem.abuf.get(k_in_name) is not None:
                cg.mem.abuf.free(k_in_name)

    # ----- Stage 4: DMA-load the staged FP16 PC scale vector -----
    # Vector entries are all `q_scale * k_scale * inv_sqrt_d_head` cast
    # to FP16 — staged at DRAM-layout time in `_layout_weights`.
    pc_scale_sym = f"{node.name}__qkt_pc_scale"
    pc_scale_dram = cg._dram_offset_required(
        pc_scale_sym,
        f"loading W8A32 QKT composite PC scale for '{node.name}'",
    )
    pc_scale_bytes = N_pad * 2  # FP16
    pc_scale_alloc = cg.mem.wbuf.alloc(f"_qkt_pc_{node.name}", pc_scale_bytes)
    cg._emit_dma_load(
        BUF_WBUF, pc_scale_alloc.offset_units, pc_scale_bytes, 0, pc_scale_dram,
    )
    if vector:
        cg._record_attention_site("scale", key_len)
    cg._emit(SyncInsn(resource_mask=0b001))

    # ----- Stage 5: FP32 output tile (M_pad × N_pad × 4 bytes) -----
    out_alloc = _abuf_alloc_fp32(cg, node.name, M_pad, N_pad)

    # ----- Stage 6: per-strip MATMUL + DEQUANT_ACCUM_FP32 -----
    out_row_units = (N_pad * cg.elem_bytes) // UNIT
    for s in range(num_strips):
        # CONFIG_TILE for one Q strip: M=1 tile (16 rows), N=full N_pad, K=full K_pad.
        # Lever C: m_exact = the real query rows landing in THIS strip
        # The array fills all 16 rows. The vector unit writes only row 0.
        # DEQUANT reuses this CONFIG and reads only the live rows.
        strip_rows = max(0, min(query_len - s * TILE, TILE))
        cg._emit(ConfigTileInsn(
            M=0, N=n_tiles - 1, K=k_tiles - 1,
            m_exact=_m_exact_rows(strip_rows, TILE),
        ))
        if vector:
            cg._record_attention_site("score", key_len)
        q_strip_off = q_int8_alloc.offset_units + (s * TILE * K_pad) // UNIT
        cg._emit(
            MatmulInsn(
                src1_buf=BUF_ABUF, src1_off=q_strip_off,
                src2_buf=BUF_WBUF, src2_off=key_wbuf.offset_units,
                dst_buf=BUF_ACCUM, dst_off=0,
                flags=0, vector=vector,
            )
        )
        cg._emit(SyncInsn(resource_mask=0b010))

        # DEQUANT_ACCUM_FP32 (M1, no _SCALED): accum × wt_scale_pc.
        # Reuses the MATMUL's CONFIG_TILE (M and N are what DEQUANT reads).
        strip_out_off = out_alloc.offset_units + s * TILE * out_row_units
        cg._emit(
            DequantAccumFp32Insn(
                src1_buf=BUF_ACCUM, src1_off=0,
                src2_buf=BUF_WBUF, src2_off=pc_scale_alloc.offset_units,
                dst_buf=BUF_ABUF, dst_off=strip_out_off,
                flags=cg.fp_precision_flag,
            )
        )
        cg._emit(SyncInsn(resource_mask=0b100))

    # Cleanup. k_int8 was freed in Stage 3 (M4-debug) when running
    # inside generate(); idempotent free here for unit tests.
    cg.mem.abuf.free(f"{node.name}__q_int8")
    cg.mem.abuf.free(f"{node.name}__k_int8")
    cg.mem.wbuf.free(key_wbuf.name)
    cg.mem.wbuf.free(f"_qkt_pc_{node.name}")

    # Trace event: FP32 scores tile. The recorded scale is the composite
    # `q_scale * k_scale * inv_sqrt_d_head` so downstream tooling can
    # recover an INT8-equivalent representation if it wants, but the
    # tile itself is real-units FP32.
    composite_scale = q_scale * k_scale * inv_sqrt_d_head
    cg._record_trace_event(
        node.name,
        BUF_ABUF,
        out_alloc.offset_units,
        M_pad,
        N_pad,
        query_len,
        key_len,
        "fp32",
        composite_scale,
    )


# ---------------------------------------------------------------------------
# M3-B: matmul_attn_v W8A32 lowering — softmax(QK^T) @ V with static dequant
# ---------------------------------------------------------------------------


def emit_matmul_attn_v_w8a16(cg: "CodeGenerator", node: "IRNode") -> None:
    """W8A32 lowering for `matmul_attn_v` (softmax(QK^T) @ V per head).

    Both inputs live in ABUF as FP32 by the time this emitter fires:
      - softmax output: produced by `emit_softmax_fp32` (M2) — FP32
        normalized probabilities in (M=seq_len, K=seq_len).
      - V tile: produced by the per-head V projection's
        `emit_matmul_w8a16` — FP32 in (K=seq_len, N=d_head).

    V is already laid out as [K, N] (no transpose needed — the MATMUL
    expects src2 in WBUF as [K, N] which is exactly V's shape). So the
    sequence is structurally similar to `emit_matmul_qkt_w8a16` minus
    the transpose step:

        FP32 softmax → QUANT_FP32_INT8 (S[s]=1/sm_scale) → INT8 ABUF scratch
        FP32 V       → QUANT_FP32_INT8 (S[s]=1/v_scale)  → INT8 ABUF scratch
        INT8 V       → BUF_COPY (no transpose)            → WBUF
        Composite PC scale (sm_scale × v_scale)           → WBUF
        MATMUL softmax_int8 @ V_wbuf                       → INT32 ACCUM
        DEQUANT_ACCUM_FP32 (M1, no _SCALED)                → FP32 attn_v in ABUF

    Static calibration scales here — same architecture as the M3-A QKT
    re-quant boundary. No 1/√d_head factor in the composite (that was
    already applied by emit_matmul_qkt_w8a16 in its dequant epilogue;
    the softmax input is the correctly-scaled attention scores, and
    softmax output values are in [0, 1] regardless of input scale).

    Scope (M3-B):
      - V pad-row zero-fill is NOT emitted in W8A32 mode. The tiny
        fixture has key_len == Kseq_pad so this never matters. Real
        GPT-2 graphs hit the NotImplementedError below until M3-C
        adds the pad-row zero-fill at the right FP32 byte size. The
        INT8 path zero-fills V's padding rows (lines 2249-2258 of
        codegen.py) because LN(zero_row) = β contaminates attention
        otherwise.

    Synthetic-fragment caveat (test fixtures only):
      In real graphs every input to attn_v is produced by an earlier
      `matmul` node whose `emit_matmul_w8a16` already allocated its
      ABUF region under `node.name`. Tests that build a synthetic
      `matmul_attn_v` fragment with graph-input names like `sm`/`v_in`
      MUST pre-allocate those inputs in `cg.mem.abuf` before
      `generate()`. Otherwise the lazy `_abuf_alloc_fp32` here may
      land them on a region that an earlier emit step's freed scratch
      occupied — the emitted scratch-QUANT instruction still writes
      there at execution time and corrupts the pre-seeded input
      bytes. The end-to-end test in `test_w8a16_codegen.py` does this
      pre-allocation explicitly; see the comment around the
      `cg.mem.abuf.alloc("v_in", ...)` calls there.
    """
    if node.op != "matmul_attn_v":
        raise NotImplementedError(
            f"emit_matmul_attn_v_w8a16 only handles op='matmul_attn_v' "
            f"(got {node.op!r})."
        )

    head_idx = node.attrs["head_idx"]
    query_len = int(node.attrs.get("query_len", node.output_shape[0]))
    key_len = int(node.attrs.get("key_len", node.attrs.get("attn_key_len", query_len)))
    head_dim = int(node.output_shape[1])
    M_pad = pad_dim(query_len)
    Kseq_pad = pad_dim(key_len)
    N_pad = pad_dim(head_dim)
    m_tiles = M_pad // TILE
    n_tiles = N_pad // TILE
    k_tiles = Kseq_pad // TILE
    # Lever B (interleaved packed attention): when this AV matmul runs while the
    # packed QK^T scores of the OTHER heads in its group are still live in
    # ACCUM[0..], `av_accum_off` (units) parks the AV output tile PAST that
    # scores block so it doesn't clobber the not-yet-dequanted rows. This lets
    # the group interleave dequant->softmax->AV per head (only 1-2 score tiles
    # live) instead of dequanting all `group` heads up front. The AV arithmetic
    # is unchanged — only the ACCUM address moves — so it is byte-exact. Default
    # 0 (writes ACCUM[0]) keeps every non-packed / grouped bundle identical.
    av_accum_off = int(node.attrs.get("av_accum_off", 0))

    # Lever A: the decode V input is the kv_load's INT8 tile (store-time
    # quantized with the same static scale this emitter would apply).
    v_int8_from_cache = bool(node.attrs.get("v_int8_from_cache"))
    if v_int8_from_cache:
        from ..emit.kv import kv_int8_full_rows  # lazy: avoids import cycle

    sm_fp32_alloc = cg.mem.abuf.get(node.inputs[0]) or _abuf_alloc_fp32(
        cg, node.inputs[0], M_pad, Kseq_pad
    )
    if v_int8_from_cache:
        # Lever A2: the kv_load lands the INT8 V straight in WBUF (the
        # MATMUL src2 home) — no ABUF staging, no helper BUF_COPY. The
        # ABUF branch remains for A1-style loads (dst not "wbuf").
        v_cache_wbuf = cg.mem.wbuf.get(node.inputs[1])
        v_cache_alloc = None
        if v_cache_wbuf is None:
            v_cache_alloc = cg.mem.abuf.get(node.inputs[1])
            if v_cache_alloc is None:
                raise KeyError(
                    f"Missing WBUF/ABUF allocation '{node.inputs[1]}' "
                    f"(int8 kv_load) for {node.name}"
                )
        # kv_load pulled pad_dim(key_len) zero-tail rows; only a layout-
        # window cap (never at GPT-2 shapes) leaves rows to zero-fill.
        loaded_rows = kv_int8_full_rows(cg, key_len)
        if loaded_rows < Kseq_pad:
            zero_pad_dram = cg._dram_offset_required(
                "__zero_pad__", f"zeroing int8 V padding rows for '{node.name}'"
            )
            if v_cache_wbuf is not None:
                fill_buf, fill_base = BUF_WBUF, v_cache_wbuf.offset_units
            else:
                fill_buf, fill_base = BUF_ABUF, v_cache_alloc.offset_units
            cg._emit_dma_load(
                fill_buf,
                fill_base + (loaded_rows * N_pad) // UNIT,
                (Kseq_pad - loaded_rows) * N_pad,
                3,
                zero_pad_dram,
            )
            cg._emit(SyncInsn(resource_mask=0b001))
    else:
        v_fp32_alloc = cg.mem.abuf.get(node.inputs[1]) or _abuf_alloc_fp32(
            cg, node.inputs[1], Kseq_pad, N_pad
        )

        # ----- M3-C: zero V's FP32 pad rows before quantization -----
        # Same reasoning as K's pad-row zero-fill in emit_matmul_qkt_w8a16:
        # LN(zero_row) = β contaminates V's padding rows downstream of the V
        # projection. Zeroing the FP32 pad rows before V-QUANT ensures the
        # attention output (softmax × V) doesn't include padded-position
        # contributions. (Softmax probabilities for padded columns are
        # already 0 — the MASKED_SOFTMAX_FP32 op masks them to -∞ before the
        # exp — so this V pad-row zero-fill is a defense-in-depth measure
        # that matches the INT8 path's behavior (see codegen._emit_attn_v
        # lines 2249-2258).
        if Kseq_pad > key_len:
            pad_rows = Kseq_pad - key_len
            v_row_units_fp32 = (N_pad * cg.elem_bytes) // UNIT
            v_pad_units = v_fp32_alloc.offset_units + key_len * v_row_units_fp32
            zero_pad_dram = cg._dram_offset_required(
                "__zero_pad__", f"zeroing V padding rows for '{node.name}'"
            )
            cg._emit_dma_load(
                BUF_ABUF,
                v_pad_units,
                pad_rows * N_pad * cg.elem_bytes,
                3,
                zero_pad_dram,
            )
            cg._emit(SyncInsn(resource_mask=0b001))

    # Static calibration scales for the attn_v re-quant boundary.
    DEFAULT_ACT_SCALE = 6.0 / 127.0
    sm_scale = float(cg.calibration_scales.get(node.inputs[0], 1.0 / 127.0))
    v_scale = float(cg.calibration_scales.get(node.inputs[1], DEFAULT_ACT_SCALE))

    # ----- Stage 1: QUANT_FP32_INT8(softmax) into an ABUF scratch -----
    # Lever C: quantize exactly the real query rows of the softmax output
    # (its pad rows are stale/masked junk either way and feed only the
    # systolic MATMUL's junk output rows, dropped by the m_exact DEQUANT).
    cg._emit(ConfigTileInsn(
        M=m_tiles - 1, N=k_tiles - 1, K=0,
        m_exact=_m_exact_rows(query_len, M_pad),
    ))
    if v_int8_from_cache and v_cache_wbuf is not None:
        cg._record_attention_site("quant", key_len)
    sreg_sm = cg._alloc_sreg()
    cg._emit(
        SetScaleInsn(
            sreg=sreg_sm, src_mode=0,
            imm16=_fp16_to_uint16(1.0 / max(sm_scale, 1e-12)),
        )
    )
    sm_int8_alloc = cg.mem.abuf.alloc(f"{node.name}__sm_int8", M_pad * Kseq_pad)
    cg._emit(
        QuantFp32Int8Insn(
            src1_buf=BUF_ABUF, src1_off=sm_fp32_alloc.offset_units,
            src2_buf=BUF_ABUF, src2_off=0,
            dst_buf=BUF_ABUF, dst_off=sm_int8_alloc.offset_units,
            sreg=sreg_sm,
            flags=cg.fp_precision_flag,
        )
    )
    cg._emit(SyncInsn(resource_mask=0b100))

    # M4-debug: free FP32 softmax output now — sm_int8 has the quantized
    # version, and softmax's last_use is this attn_v. At GPT-2 scale
    # this frees 16 KB ABUF before v_int8 alloc. Same size gate as V.
    sm_size_bytes = M_pad * Kseq_pad * cg.elem_bytes
    if sm_size_bytes >= 16 * 1024:
        sm_in_name = node.inputs[0]
        if cg.last_uses.get(sm_in_name, -1) <= cg.current_node_idx:
            if cg.mem.abuf.get(sm_in_name) is not None:
                cg.mem.abuf.free(sm_in_name)

    # ----- Stage 2: QUANT_FP32_INT8(V) into an ABUF scratch -----
    # Lever A: skipped for cache-int8 V — the kv_load tile IS the INT8 V.
    if v_int8_from_cache:
        v_int8_off = v_cache_alloc.offset_units if v_cache_alloc is not None else None
    else:
        cg._emit(ConfigTileInsn(M=k_tiles - 1, N=n_tiles - 1, K=0))
        sreg_v = cg._alloc_sreg()
        cg._emit(
            SetScaleInsn(
                sreg=sreg_v, src_mode=0,
                imm16=_fp16_to_uint16(1.0 / max(v_scale, 1e-12)),
            )
        )
        v_int8_alloc = cg.mem.abuf.alloc(f"{node.name}__v_int8", Kseq_pad * N_pad)
        cg._emit(
            QuantFp32Int8Insn(
                src1_buf=BUF_ABUF, src1_off=v_fp32_alloc.offset_units,
                src2_buf=BUF_ABUF, src2_off=0,
                dst_buf=BUF_ABUF, dst_off=v_int8_alloc.offset_units,
                sreg=sreg_v,
                flags=cg.fp_precision_flag,
            )
        )
        cg._emit(SyncInsn(resource_mask=0b100))
        v_int8_off = v_int8_alloc.offset_units

    # ----- Stage 3: BUF_COPY V_int8 (ABUF) → V (WBUF), no transpose -----
    # V's natural layout is [K, N] = [seq_len, d_head], which is what
    # MATMUL expects for src2. No transpose needed.
    # Lever A2: skipped entirely when the kv_load already landed the INT8
    # V in WBUF — the helper copy (2 cyc / 16 B, serialized against every
    # engine) drops out of the per-core critical path.
    if v_int8_from_cache and v_cache_wbuf is not None:
        v_wbuf = v_cache_wbuf
    else:
        length_units = (Kseq_pad * N_pad) // UNIT
        v_wbuf = cg.mem.wbuf.alloc(f"v_head{head_idx}_{node.name}", Kseq_pad * N_pad)
        cg._emit(
            BufCopyInsn(
                src_buf=BUF_ABUF, src_off=v_int8_off,
                dst_buf=BUF_WBUF, dst_off=v_wbuf.offset_units,
                length=length_units,
                src_rows=0,
                transpose=0,
            )
        )
        cg._emit(SyncInsn(resource_mask=0b001))

        # M4-debug: same as QKT — free FP32 V (v_loaded) and V_int8 ABUF
        # regions now since the MATMUL reads V from WBUF, not ABUF. At
        # GPT-2 decode 256-token scale this frees 64 KB + 16 KB = 80 KB.
        # (Cache-int8 path: the only ABUF copy is the kv_load tile itself.)
        # Gated by v_size >= 16 KB to preserve unit-test allocation
        # inspection at d_head=64 / seq_len=16 (= 4 KB v_loaded).
        v_size_bytes = Kseq_pad * N_pad * (1 if v_int8_from_cache else cg.elem_bytes)
        if v_size_bytes >= 16 * 1024:
            if not v_int8_from_cache:
                cg.mem.abuf.free(f"{node.name}__v_int8")
            v_in_name = node.inputs[1]
            if cg.last_uses.get(v_in_name, -1) <= cg.current_node_idx:
                if cg.mem.abuf.get(v_in_name) is not None:
                    cg.mem.abuf.free(v_in_name)

    # ----- Stage 4: DMA-load the staged FP16 PC scale vector -----
    pc_scale_sym = f"{node.name}__attn_v_pc_scale"
    pc_scale_dram = cg._dram_offset_required(
        pc_scale_sym,
        f"loading W8A32 attn_v composite PC scale for '{node.name}'",
    )
    pc_scale_bytes = N_pad * 2  # FP16
    pc_scale_alloc = cg.mem.wbuf.alloc(f"_attn_v_pc_{node.name}", pc_scale_bytes)
    cg._emit_dma_load(
        BUF_WBUF, pc_scale_alloc.offset_units, pc_scale_bytes, 0, pc_scale_dram,
    )
    cg._emit(SyncInsn(resource_mask=0b001))

    # ----- Item-1 KV prefetch: stream the NEXT head's V into WBUF now -----
    # Issued AFTER the pc-scale drain above (so that barrier never catches this
    # load) and BEFORE the MATMUL below (which uses SYNC 0b010, systolic-only),
    # so this V DMA overlaps the current head's AV MATMUL. The next head's
    # kv_load is a no-op (kv_prefetched) and its own pc-scale SYNC 0b001 drains
    # this tile before it reads it. Same DMA‖systolic Port-A(write WBUF) /
    # Port-W(read WBUF) / Port-S(ACCUM) discipline as the weight prefetch — the
    # systolic never drives shared Port A during a dense MATMUL, so this is
    # collision-free by construction. See [[dma_compute_overlap]].
    _pf_head = node.attrs.get("v_prefetch_next_head")
    if (_pf_head is not None and v_int8_from_cache and cg.kv_layout is not None):
        from ..kv_cache import normalize_kv_kind  # lazy: import cycle
        from ..emit.kv import kv_int8_full_rows    # lazy: import cycle
        _pf_name = node.attrs["v_prefetch_next_name"]
        _pf_klen = int(node.attrs.get("v_prefetch_key_len", key_len))
        _pf_stream = int(node.attrs["stream"])
        _pf_layer = int(node.attrs["block_idx"])
        _pf_entry = cg.kv_layout.entry(
            _pf_layer, normalize_kv_kind("value"), int(_pf_head), _pf_stream
        )
        _pf_Kseq = pad_dim(_pf_klen)
        _pf_Npad = pad_dim(head_dim)
        _pf_alloc = cg.mem.wbuf.alloc(_pf_name, _pf_Kseq * _pf_Npad)  # INT8, 1 B/elem
        _pf_rows = kv_int8_full_rows(cg, _pf_klen)
        # Deferred load (NO trailing SYNC): mirrors emit_kv_load's decode
        # tokens>1 int8 branch — full context from position 0, base-relocated.
        cg._emit_dma_load(
            BUF_WBUF, _pf_alloc.offset_units, _pf_rows * head_dim, 2, 0,
            dram_off_units=_pf_entry.dram_off_units,
            relocation_symbol=_pf_entry.base_symbol,
        )
        cg._record_attention_site("value", _pf_klen)

    # Decide before retaining the first AV output; waiting until a later
    # allocation fails cannot rescue the following packed QKT's scratch.
    spill_output = _spill_batched_av_cohort(cg, node, M_pad, N_pad, Kseq_pad)
    # ----- Stage 5: FP32 output tile (M_pad × N_pad × 4 bytes) -----
    out_alloc = _abuf_alloc_fp32(cg, node.name, M_pad, N_pad)

    # ----- Stage 6: MATMUL + DEQUANT_ACCUM_FP32 -----
    # The attn_v matmul is small enough on tiny fixtures (seq_len=16,
    # d_head=16, so the M_pad × N_pad × 4 = 1024B output fits in any
    # ACCUM region) that we don't strip-mine — single MATMUL covering
    # the full output. Real GPT-2 graphs hit the M3-C sizing-guard
    # path; M3-B's NotImplementedError above ensures we don't silently
    # produce a malformed bundle there.
    # Lever C: the DEQUANT epilogue writes exactly the real query rows of
    # attn_v; pad rows stay stale and are re-zeroed by the next matmul's
    # MAX_ABS pad-row fill before they influence any scale.
    cg._emit(ConfigTileInsn(
        M=m_tiles - 1, N=n_tiles - 1, K=k_tiles - 1,
        m_exact=_m_exact_rows(query_len, M_pad),
    ))
    if v_int8_from_cache and v_cache_wbuf is not None:
        cg._record_attention_site("av", key_len)
    cg._emit(
        MatmulInsn(
            src1_buf=BUF_ABUF, src1_off=sm_int8_alloc.offset_units,
            src2_buf=BUF_WBUF, src2_off=v_wbuf.offset_units,
            dst_buf=BUF_ACCUM, dst_off=av_accum_off,
            flags=0,
        )
    )
    cg._emit(SyncInsn(resource_mask=0b010))

    # DEQUANT_ACCUM_FP32: accum × wt_scale_pc → FP{32,16} attn_v in ABUF.
    cg._emit(
        DequantAccumFp32Insn(
            src1_buf=BUF_ACCUM, src1_off=av_accum_off,
            src2_buf=BUF_WBUF, src2_off=pc_scale_alloc.offset_units,
            dst_buf=BUF_ABUF, dst_off=out_alloc.offset_units,
            flags=cg.fp_precision_flag,
        )
    )
    cg._emit(SyncInsn(resource_mask=0b100))

    # Cleanup.
    cg.mem.abuf.free(f"{node.name}__sm_int8")
    cg.mem.abuf.free(f"{node.name}__v_int8")
    if v_int8_from_cache and v_cache_wbuf is not None:
        # A2: the MATMUL consumed the kv_load's WBUF tile directly; free it
        # here (generate()'s last-use sweep only covers ABUF allocations).
        cg.mem.wbuf.free(node.inputs[1])
    else:
        cg.mem.wbuf.free(f"v_head{head_idx}_{node.name}")
    cg.mem.wbuf.free(f"_attn_v_pc_{node.name}")

    # Both the established large-window path and short-window cohorts that
    # cannot be admitted spill only after the dequantization has completed.
    # concat_heads/gather_rows reload each tile without changing arithmetic.
    if spill_output:
        cg._spill_fp32_tile_to_dram(node.name, out_alloc, M_pad, N_pad)
        # _spill freed the ABUF; concat_heads detects this via
        # dram_temp_fp32_outputs[node.name] and reloads on demand.

    # Trace event: FP32 attn_v tile. The recorded scale is the composite
    # `sm_scale × v_scale` (= 1.0 in real units, the FP32 tile is already
    # in real units — the scale is for INT8-equivalent recovery tooling).
    composite_scale = sm_scale * v_scale
    cg._record_trace_event(
        node.name,
        BUF_ABUF,
        out_alloc.offset_units,
        M_pad,
        N_pad,
        query_len,
        head_dim,
        "fp32",
        composite_scale,
    )
