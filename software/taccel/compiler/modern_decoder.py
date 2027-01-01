"""Lower a small Llama or Qwen2 decoder to self-contained W8A16 programs.

Process prompt rows and independent streams in order. Each row runs the
entire decoder on the core. A continuation takes the previous raw KV bytes
as input. No floating-point activation is supplied by the host.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np

from ..assembler.assembler import ProgramBinary
from ..isa.encoding import encode
from ..isa.instructions import (
    BufCopyInsn, ConfigAttnInsn, ConfigTileInsn, DequantAccumFp32ScaledInsn,
    HaltInsn, LoadInsn, MatmulInsn, MaskedSoftmaxFp32Insn, MaxAbsReduceFp32Insn,
    QuantFp32Int8Insn, RmsNormInsn, RopeInsn, SetAddrHiInsn, SetAddrLoInsn,
    SetScaleInsn, StoreInsn, SwiGluInsn, SyncInsn, VaddFp32Insn,
)
from ..isa.opcodes import (
    ABUF_SIZE, BUF_ABUF, BUF_ACCUM, BUF_WBUF, MATMUL_VECTOR_MAX_KEYS,
    MATMUL_VECTOR_WIDTHS, WBUF_SIZE,
)
from .frontend.modern import ModernModel
from .kv_cache import build_kv_cache_layout
from .memory_alloc import BufferAllocator, UNIT
from .modern_data import ModernCache, ModernProgram, PackedDecoder
from .options import CompilerOptions
from .qkt_selection import qkt_service_cycles
from .tiler import TILE, pad_dim


class ModernDecoder:
    """Compile serial, lockstep prefill and decode for the integrated simulator."""

    def __init__(self, model: ModernModel, *, capacity: int | None = None,
                 kv_scale: float = 1/64):
        c = model.config
        capacity = c.max_seq_len if capacity is None else capacity
        if (isinstance(capacity, bool) or not isinstance(capacity, Integral)
                or not 1 <= capacity <= min(1024, c.max_seq_len)):
            raise ValueError("Choose a cache capacity within the model context and 1..1024")
        if max(c.d_model, c.mlp_dim) > 1024:
            raise ValueError("Hidden and FFN widths must each fit one 1024-element SFU row")
        if pad_dim(c.vocab_size) > 16384:
            raise ValueError("The logits buffer supports up to 16384 tokens")
        if c.d_head * pad_dim(capacity) > WBUF_SIZE:
            raise ValueError("A single head's key or value matrix exceeds WBUF")
        self.packed = PackedDecoder(model, int(capacity), kv_scale)

    def compile(self, tokens, *, cache: ModernCache | None = None,
                options: CompilerOptions = CompilerOptions()) -> ModernProgram:
        """Compile [batch, steps] integer tokens and optionally resume a previous cache."""
        c = self.packed.config
        tokens = np.asarray(tokens)
        if (tokens.ndim != 2 or not tokens.size or tokens.dtype.kind not in "iu"
                or tokens.min() < 0 or tokens.max() >= c.vocab_size):
            raise ValueError("Expected nonempty [batch, steps] token IDs in vocabulary")
        batch, steps = tokens.shape
        start = cache.length if cache is not None else 0
        if (type(start) is not int or start < 0 or start + steps > self.packed.capacity
                or (cache is not None and start == 0)):
            raise ValueError("Invalid history or cache capacity exceeded")
        layout = build_kv_cache_layout(c, self.packed.capacity, n_streams=batch, pad_streams=True)
        if cache is not None and (cache.model_id != self.packed.model_id or cache.batch != batch
                                  or len(cache.data) != layout.kv_cache_size):
            raise ValueError("History belongs to another model, batch or cache layout")

        # Each call contains exactly one copy of the immutable weights.
        data = self.packed.data.copy()
        logits_offset = len(data)
        stride = pad_dim(c.vocab_size) * 2
        data.extend(bytes(stride * steps * batch))
        cache_base = len(data)
        data.extend(cache.data if cache is not None else bytes(layout.kv_cache_size))
        emitter = _Emitter(self.packed, layout, cache_base,
                           options.qkt_vector and start > 0 and steps == 1,
                           options.stream_gemv and batch == 1 and start > 0 and steps == 1)
        for stream in range(batch):
            for i in range(steps):
                emitter.token(int(tokens[stream, i]), stream, start + i,
                              logits_offset + (stream * steps + i) * stride)
        program = emitter.finish(bytes(data))
        return ModernProgram(program, self.packed.model_id, layout, logits_offset,
                             c.vocab_size, start, steps, emitter.vector_ops)


class _Emitter:
    def __init__(self, packed, layout, cache_base, vector, stream):
        self.p = packed
        self.c = c = packed.config
        self.layout = layout
        self.cache_base = cache_base
        self.vector = vector
        self.stream = stream
        self.vector_ops = 0
        self.words = bytearray()
        self.page = None
        self.relocations = []
        # All products have one live row. Reserve 16 full INT8 rows for
        # ordinary array reads even when the SFU wrote only the first one.
        self.abuf = BufferAllocator(BUF_ABUF, ABUF_SIZE)
        self.a = {}
        for name, width in (
            ("x", c.d_model), ("residual", c.d_model), ("norm", c.d_model),
            ("q", c.d_model), ("k", c.n_kv_head*c.d_head), ("v", c.n_kv_head*c.d_head),
            ("rotated", c.d_head), ("heads", c.d_model), ("projected", c.d_model),
            ("scores", pad_dim(packed.capacity)), ("probs", pad_dim(packed.capacity)),
            ("gate", c.mlp_dim), ("up", c.mlp_dim), ("gated", c.mlp_dim),
            ("logits", pad_dim(c.vocab_size)),
        ):
            self.a[name] = self.abuf.alloc(name, 2*width).offset_units
        width = max(c.d_model, c.mlp_dim, pad_dim(packed.capacity))
        self.scratch = self.abuf.alloc("quant", TILE*width).offset_units
        self.emit(SetScaleInsn(sreg=2, imm16=packed.inverse))

    def emit(self, insn, sync=0):
        self.words.extend(encode(insn))
        if sync:
            self.words.extend(encode(SyncInsn(resource_mask=sync)))

    def set_base(self, offset):
        self.relocations.append((len(self.words), offset))
        self.emit(SetAddrLoInsn(addr_reg=0))
        self.emit(SetAddrHiInsn(addr_reg=0))

    def dma(self, addr, size, buf=BUF_WBUF, off=0, *, store=False, transpose=0):
        # Keep the 16-bit offset within reach. Relocate each 1 MiB page
        # after instruction emission determines the unified DRAM data base.
        page, delta = divmod(addr, 1 << 20)
        if page != self.page:
            self.page = page
            self.set_base(page << 20)
        if addr % UNIT or size % UNIT or not 0 < size <= 65535*UNIT:
            raise ValueError("Unaligned or oversized decoder DMA")
        cls = StoreInsn if store else LoadInsn
        self.emit(cls(buf_id=buf, sram_off=off, xfer_len=size//UNIT, dram_off=delta//UNIT,
                      transpose=int(bool(transpose)), cols_log2=transpose.bit_length()-5 if transpose else 0),
                  sync=1)

    def finish(self, data):
        self.emit(HaltInsn())
        base = pad_dim(len(self.words))
        for offset, relative_addr in self.relocations:
            addr = base + relative_addr
            self.words[offset:offset+16] = (
                encode(SetAddrLoInsn(addr_reg=0, imm28=addr & 0xfffffff))
                + encode(SetAddrHiInsn(addr_reg=0, imm28=addr >> 28)))
        return ProgramBinary(instructions=bytes(self.words), insn_count=len(self.words)//8,
                             data_base=base, data=data)

    def tile(self, n, k=TILE):
        self.emit(ConfigTileInsn(M=0, N=n//TILE-1, K=k//TILE-1, m_exact=1))

    def quant(self, src, width, *, fixed=False):
        self.tile(width)
        if not fixed:
            # MAX_ABS writes the inverse and forward scales to S0 and S1.
            self.emit(MaxAbsReduceFp32Insn(src1_off=src, sreg=0, flags=1), sync=4)
        self.emit(QuantFp32Int8Insn(src1_off=src, dst_off=self.scratch,
                                    sreg=2 if fixed else 0, flags=1), sync=4)

    def product(self, n, k, scales, dst, *, vector=False, stream=False):
        self.tile(n, k)
        self.emit(MatmulInsn(src1_off=self.scratch, src2_buf=0 if stream else BUF_WBUF,
                             dst_buf=BUF_ACCUM, vector=vector, stream=stream), sync=2)
        self.vector_ops += int(vector)
        # The product is complete. Reuse WBUF for the scales and biases.
        self.dma(scales, 4*n)
        self.emit(DequantAccumFp32ScaledInsn(src1_buf=BUF_ACCUM, src2_buf=BUF_WBUF,
                                             dst_off=dst, sreg=1, flags=1), sync=4)

    def projection(self, name, src, dst):
        blocks = self.p.matrices[name]
        self.quant(src, blocks[0].inputs)
        for block in blocks:
            if self.stream:
                # PackedDecoder already caps each contiguous [K,N] block
                # at 1024 channels and 256 KiB. R0 now points at the block
                # itself, so the next ordinary DMA must restore its page.
                self.set_base(block.matrix)
                self.page = None
            else:
                self.dma(block.matrix, block.inputs * block.outputs)
            self.product(block.outputs, block.inputs, block.metadata, dst, stream=self.stream)
            dst += block.outputs * 2 // UNIT

    def norm(self, name, src):
        self.dma(self.p.norms[name], 2*self.c.d_model + UNIT)
        self.tile(self.c.d_model)
        self.emit(RmsNormInsn(src1_off=src, dst_off=self.a["norm"]), sync=4)

    def rotate(self, src, pos):
        d = self.c.d_head
        self.dma(self.p.rope + pos*2*d, 2*d)
        self.tile(d)
        self.emit(RopeInsn(src1_off=src, dst_off=self.a["rotated"]), sync=4)

    def add(self, src, dst):
        self.tile(self.c.d_model)
        self.emit(VaddFp32Insn(src1_off=src, src2_off=self.a["projected"],
                               dst_off=dst, flags=1), sync=4)

    def cache_addr(self, layer, kind, head, stream):
        return self.cache_base + self.layout.entry(layer, kind, head, stream).byte_offset

    def update_cache(self, layer, stream, pos):
        # Rotate keys before caching. Values never receive position encoding.
        d = self.c.d_head
        for head in range(self.c.n_kv_head):
            offset = head * d * 2 // UNIT
            self.rotate(self.a["k"] + offset, pos)
            for kind, src in (("key", self.a["rotated"]), ("value", self.a["v"] + offset)):
                self.quant(src, d, fixed=True)
                address = self.cache_addr(layer, kind, head, stream) + pos*d
                self.dma(address, d, BUF_ABUF, self.scratch, store=True)

    def attention(self, layer, stream, pos):
        d = self.c.d_head
        n = pad_dim(pos + 1)
        array_cost, vector_cost = qkt_service_cycles(1, d, n, packed=False)
        vector = (self.vector and d in MATMUL_VECTOR_WIDTHS
                  and n <= MATMUL_VECTOR_MAX_KEYS and vector_cost < array_cost)
        for head in range(self.c.n_head):
            kv = self.c.kv_head(head)
            offset = head * d * 2 // UNIT
            self.rotate(self.a["q"] + offset, pos)
            self.quant(self.a["rotated"], d)
            key = self.cache_addr(layer, "key", kv, stream)
            if vector:
                self.dma(key, n*d)
            elif d in (16, 32, 64):
                self.dma(key, n*d, transpose=d)
            else:
                # The DMA transpose supports only 16, 32 and 64 columns.
                # Transpose a staged copy for other array-compatible widths.
                if n // TILE > 63:
                    raise ValueError("Key transpose exceeds the BUF_COPY row field")
                tmp = self.abuf.alloc("keys", n*d)
                self.dma(key, n*d, BUF_ABUF, tmp.offset_units)
                self.emit(BufCopyInsn(src_buf=BUF_ABUF, src_off=tmp.offset_units,
                                      dst_buf=BUF_WBUF, dst_off=0, length=n*d//UNIT,
                                      src_rows=n//TILE, transpose=1))
                self.abuf.free(tmp.name)
            self.product(n, d, self.p.qk[n], self.a["scores"], vector=vector)
            self.emit(ConfigAttnInsn(query_row_base=pos, valid_kv_len=pos + 1, mode=1))
            self.emit(MaskedSoftmaxFp32Insn(src1_off=self.a["scores"],
                                             dst_off=self.a["probs"], flags=1), sync=4)
            self.quant(self.a["probs"], n)
            self.dma(self.cache_addr(layer, "value", kv, stream), n*d)
            self.product(d, n, self.p.av, self.a["heads"] + offset)

    def token(self, token_id, stream, pos, logits):
        c, a = self.c, self.a
        self.dma(self.p.embedding + token_id*2*c.d_model, 2*c.d_model, BUF_ABUF, a["x"])
        for layer in range(c.n_layer):
            p = f"model.layers.{layer}"
            self.norm(p + ".input_layernorm", a["x"])
            for kind in ("q", "k", "v"):
                self.projection(f"{p}.self_attn.{kind}_proj", a["norm"], a[kind])
            self.update_cache(layer, stream, pos)
            self.attention(layer, stream, pos)
            self.projection(p + ".self_attn.o_proj", a["heads"], a["projected"])
            self.add(a["x"], a["residual"])
            self.norm(p + ".post_attention_layernorm", a["residual"])
            for kind in ("gate", "up"):
                self.projection(f"{p}.mlp.{kind}_proj", a["norm"], a[kind])
            self.tile(c.mlp_dim)
            self.emit(SwiGluInsn(src1_off=a["gate"], src2_off=a["up"], dst_off=a["gated"]), sync=4)
            self.projection(p + ".mlp.down_proj", a["gated"], a["projected"])
            self.add(a["residual"], a["x"])

        self.norm("model.norm", a["x"])
        self.projection("lm_head", a["norm"], a["logits"])
        self.dma(logits, 2*pad_dim(c.vocab_size), BUF_ABUF, a["logits"], store=True)
