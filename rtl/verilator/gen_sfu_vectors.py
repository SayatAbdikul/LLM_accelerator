#!/usr/bin/env python3
"""Multi-shape vectors for every legal generation-2 SFU opcode (0x17-0x1F).

The expected values come from the FROZEN golden simulator, imported read-only
and driven through its own dispatch (`Simulator._execute` -> `_exec_*_fp32`),
the same oracle `software/tools/gen_gen2_fixtures.py` uses.  This script only
shapes the stimulus; it contains no second model of any operation.  Nothing
under rtl/verilator/fixtures/gen2/ is read or written; output goes to the
ignored build/ directory.

Each case is a small self-contained program (CONFIG_TILE, optional
CONFIG_ATTN / SET_SCALE, one or more R-type ops each followed by SYNC, HALT)
plus SRAM pre-load images and the regions / scale registers to compare after
the run.  `test_sfu --vectors FILE` executes the program words verbatim, so
the bench computes nothing itself.

File format (all little-endian), version 2:

    "SFUVEC01"  u32 version  u32 n_cases
    n_cases x {
      u32 rec_bytes                      (bytes after this field)
      u32 opcode (0 = multi-op case)  u32 M  u32 N  u32 seed  u32 timeout
      str op  str cls  str label         (u16 length + ASCII)
      u32 n_prog   n_prog x u64 word
      u32 n_pre    n_pre  x { u32 buf  u32 byte_off  u32 mode  u32 nbytes
                              mode 0: nbytes raw bytes
                              mode 1: u32 pattern16 (repeated) }
      u32 n_chk    n_chk  x { u32 kind  u32 buf|sreg  u32 byte_off  u32 nbytes
                              u32 cols  u32 policy_band  u32 ceiling
                              nbytes expected bytes
                              kind 5 only: nbytes mask-image bytes }
    }

Check kinds: 1 = FP16 tile, 2 = INT8 tile, 3 = raw guard bytes, 4 = scale
register, 5 = masked-softmax FP16 tile.  `policy_band` is the frozen per-op
FP16-ULP band (0 for every op except GELU = 3).  `ceiling` is what the bench
asserts: 0 means bit-exact (signed zero and non-finite encodings included),
which is what every op except GELU and masked softmax gets.  For GELU the
bench prints the full ULP histogram per class and fails above the ceiling,
which equals the policy band.

Masked softmax (kind 5) has no asserted numeric tolerance in this file.  The
frozen 0-ULP policy was established on one fixture; on other data the golden
model (NumPy pairwise sum, np.exp) and the RTL (sequential sum, its own exp)
differ by 1 FP16 ULP on a few elements in 10^5.  What to do about that is a
bench option, not something this file decides (`test_sfu --vectors FILE
--softmax-mode report|ceiling=N`, Makefile SFU_VECTORS_SOFTMAX_MODE): `report`
prints the ULP distances and never fails on them, `ceiling=N` fails above N.
Independent of that option the bench compares bit-exactly, always:
  * every masked position.  They are taken from the oracle, not from a mask
    formula: the record carries a second golden image, the output of the same
    CONFIG_TILE / CONFIG_ATTN context for a tile of all-equal keys, which is
    1/(visible keys) at a visible position and exactly +0 at a masked one.
    Where that image is 0x0000 the DUT has to hold 0x0000.
  * every element of a tile whose header field `ceiling` is 1 (it is an
    `exact` flag for kind 5, not a ULP count).  The flag is set for the
    'const' class only: all visible keys equal, so the result is exact by
    construction, and finish() refuses the flag unless the expected tile is
    bit-identical to the mask image.  These tiles are what asserts the mask
    geometry at the visible positions.
  * non-finite encodings and the sign of zero (they have no ULP distance), the
    guard rows around the destination, and the row count: the destination is
    pre-filled with a NaN pattern, so an element the DUT did not write can
    never pass as a numeric difference.

Every class is generated and compared on every run; there is no opt-out (the
numeric elements of masked softmax follow the bench option above).  Six
classes pin the five RTL / golden divergences that this gate found and that
have been fixed since:
dequant/i32_inexact and dequant_scaled/i32_inexact (one root cause),
dequant_scaled/neg_zero_act, quant/nonfinite_scale, quant/nan_in and
quant/huge_product (see the comments at their definitions).
"""
import argparse
import hashlib
import json
import struct
import sys
import zlib
from collections import namedtuple
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'software'))

from taccel.golden_model.simulator import Simulator  # noqa: E402
from taccel.golden_model.state import MachineState  # noqa: E402
from taccel.isa.encoding import encode  # noqa: E402
from taccel.isa.instructions import (  # noqa: E402
    ConfigAttnInsn, ConfigTileInsn, DequantAccumFp32Insn,
    DequantAccumFp32ScaledInsn, GeluFp32Insn, HaltInsn, LayernormFp32Insn,
    MaskedSoftmaxFp32Insn, MaxAbsReduceFp32Insn, QuantFp32Int8Insn,
    SetScaleInsn, SyncInsn, VaddFp32Insn,
)
from taccel.isa.opcodes import (  # noqa: E402
    ABUF_SIZE, ACCUM_SIZE, BUF_ABUF, BUF_ACCUM, BUF_WBUF, WBUF_SIZE, Opcode,
)

MAGIC = b'SFUVEC01'
VERSION = 2
CHK_FP16, CHK_I8, CHK_RAW, CHK_SREG, CHK_SMAX = 1, 2, 3, 4, 5
BUF_BYTES = {BUF_ABUF: ABUF_SIZE, BUF_WBUF: WBUF_SIZE, BUF_ACCUM: ACCUM_SIZE}
BUF_ROWS = {b: n // 16 for b, n in BUF_BYTES.items()}

# The eight legal gen-2 SFU opcodes, taken from the ISA.  0x1C SOFTMAX_FP32 is
# Python-only (RTL: FAULT_ILLEGAL_OP), so it is deliberately absent.
OPS = {
    'dequant': Opcode.DEQUANT_ACCUM_FP32,
    'quant': Opcode.QUANT_FP32_INT8,
    'vadd': Opcode.VADD_FP32,
    'layernorm': Opcode.LAYERNORM_FP32,
    'gelu': Opcode.GELU_FP32,
    'masked_softmax': Opcode.MASKED_SOFTMAX_FP32,
    'dequant_scaled': Opcode.DEQUANT_ACCUM_FP32_SCALED,
    'max_abs_reduce': Opcode.MAX_ABS_REDUCE_FP32,
}
_isa_fp32 = {int(o) for o in Opcode if 0x17 <= int(o) <= 0x1F}
assert _isa_fp32 - {int(Opcode.SOFTMAX_FP32)} == {int(o) for o in OPS.values()}, \
    'ISA gen-2 SFU opcode set changed: extend gen_sfu_vectors.py'

NS = (16, 64, 128, 768, 1024)
SENTINEL = 0xA55A      # pre-fill of every destination + its guard rows
SENTINEL_NAN = 0xFE5A  # same for masked-softmax destinations: a NaN, because
                       # 0xA55A is a finite FP16 and softmax elements can be
                       # report-only; an unwritten element must still fail
POISON = 0x7BFF        # FP16 65504 / INT32 0x7BFF7BFF next to every source
GUARD_ROWS = 4

# Frozen per-op FP16-ULP policy (isa_generation_freeze.md "Approximation
# bands"; the bands the fixture tests in test_sfu.cpp use).
POLICY_BAND = {'gelu': 3}

# Asserted ceiling per (op, class).  0 = the class is asserted bit-exact.
# Classes not listed use DEFAULT.  Masked softmax is deliberately absent: its
# numeric comparison mode is a bench option (see the module docstring), and
# this file only says which of its elements are exact in every mode.
CEILING = {
    # Measured maximum is 3 ULP (== the frozen band) in all three builds.
    'gelu': {'DEFAULT': 3},
}

# Classes that get their own cases on top of DEQ_CLASSES / DEQS_CLASSES; they
# are not part of the per-column 'mix' blocks.  Ordinary asserted classes, each
# pinning a divergence this gate found (all three builds; fixed in the RTL):
#   i32_inexact   INT32 -> FP32 has to round to nearest-even when |acc| >= 2^24
#                 is not exactly representable (it used to truncate).
#   neg_zero_act  S[sreg] = -0.0 has to stay -0.0 (it used to be decoded as
#                 +0.0), which decides the sign of a zero result.
DEQ_EXTRA_CLASSES = {
    'dequant': ('i32_inexact',),
    'dequant_scaled': ('i32_inexact', 'neg_zero_act'),
}


def ceiling(op, cls):
    table = CEILING.get(op)
    if table is None:
        return 0
    return table.get(cls, table['DEFAULT'])


# --------------------------------------------------------------------------
# Deterministic stimulus source: raw PCG64 words only (stream-stable across
# NumPy versions), never a Generator distribution.
# --------------------------------------------------------------------------
class Rng:
    def __init__(self, *key):
        words = [zlib.crc32(k.encode()) if isinstance(k, str) else int(k) & 0xFFFFFFFF
                 for k in key]
        self.bg = np.random.PCG64(np.random.SeedSequence(words))

    def raw(self, shape):
        shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        n = int(np.prod(shape)) if shape else 1
        return self.bg.random_raw(max(n, 1))[:n].reshape(shape)

    def u01(self, shape):
        return (self.raw(shape) >> np.uint64(11)).astype(np.float64) / float(1 << 53)

    def uniform(self, lo, hi, shape):
        return lo + (hi - lo) * self.u01(shape)

    def ints(self, lo, hi, shape):          # integers in [lo, hi)
        return (self.raw(shape) % np.uint64(hi - lo)).astype(np.int64) + lo

    def int(self, lo, hi):
        return int(self.ints(lo, hi, 1)[0])

    def pick(self, values, shape):
        return np.asarray(values)[self.ints(0, len(values), shape)]

    def sign(self, shape):                  # +1.0 / -1.0
        return 1.0 - 2.0 * self.ints(0, 2, shape)

    def perm(self, n):
        order = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.int(0, i + 1)
            order[i], order[j] = order[j], order[i]
        return order


def f16(x):
    """float64 -> FP16 bits, saturating at +-65504 (never creates Inf)."""
    x = np.clip(np.asarray(x, np.float64), -65504.0, 65504.0)
    return x.astype(np.float16).view(np.uint16).astype(np.uint16)


def f16_val(bits):
    return np.asarray(bits, np.uint16).view(np.float16).astype(np.float64)


def fp_uniform(r, shape, mag):
    return f16(r.uniform(-mag, mag, shape))


def fp_rawfinite(r, shape):
    b = (r.raw(shape) & np.uint64(0xFFFF)).astype(np.uint16)
    b[(b & 0x7C00) == 0x7C00] &= 0xFBFF           # exponent 31 -> 30
    return b


def fp_subnormal(r, shape):
    """+-0, every subnormal, and the two smallest normals."""
    return (r.ints(0, 0x402, shape) | (r.ints(0, 2, shape) << 15)).astype(np.uint16)


def u16le(a):
    return np.ascontiguousarray(a, dtype='<u2').tobytes()


def i32le(a):
    return np.ascontiguousarray(a, dtype='<i4').tobytes()


# --------------------------------------------------------------------------
# Case container: mirrors every pre-load into the golden state, runs the
# program through the golden simulator, snapshots the expected regions.
# --------------------------------------------------------------------------
Region = namedtuple('Region', 'off gb ga rows')


def layout(r, total_rows, sizes):
    """Random non-overlapping placement of `sizes` (16-byte rows) in a buffer.

    Returns one Region per size (input order) with the guard rows it owns.
    """
    n = len(sizes)
    slack = total_rows - sum(sizes)
    if slack < 0:
        raise ValueError('regions do not fit the buffer')
    order = r.perm(n)
    gaps, rem = [], slack
    for _ in range(n + 1):
        g = min(rem, r.int(0, 2 * GUARD_ROWS + 4))
        gaps.append(g)
        rem -= g
    where = r.int(0, 4)                 # 0: at the start, 1: at the end, else random
    base = 0 if where == 0 else rem if where == 1 else r.int(0, rem + 1)
    gaps[0] += base
    gaps[n] += rem - base
    out, cur = [None] * n, 0
    for pos, idx in enumerate(order):
        cur += gaps[pos]
        before, after = gaps[pos], gaps[pos + 1]
        gb = min(GUARD_ROWS, before if pos == 0 else before // 2)
        ga = min(GUARD_ROWS, after if pos == n - 1 else after - after // 2)
        out[idx] = Region(cur, gb, ga, sizes[idx])
        cur += sizes[idx]
    return out


class Case:
    def __init__(self, op, cls, M, N, seed, tag=''):
        self.op, self.cls, self.M, self.N, self.seed = op, cls, M, N, seed
        self.opcode = int(OPS[op]) if op in OPS else 0
        self.label = f'{op}/{cls}/M{M}xN{N}{tag}/s{seed}'
        self.rng = Rng(self.label)
        self.st = MachineState()
        self.sim = Simulator(self.st)
        self.prog, self.pre, self.chk = [], [], []
        self.timeout = 20000
        self.notes = []

    def _write(self, buf, off, data):
        if off < 0 or off + len(data) > BUF_BYTES[buf]:
            raise ValueError('pre-load outside the buffer')
        if buf == BUF_ACCUM:
            self.st.accum.view(np.uint8)[off:off + len(data)] = np.frombuffer(data, np.uint8)
        else:
            self.st.get_buffer(buf)[off:off + len(data)] = data

    def preload(self, buf, off, data):
        data = bytes(data)
        self._write(buf, off, data)
        self.pre.append((buf, off, 0, data))

    def fill(self, buf, off, nbytes, pat16):
        if nbytes:
            self._write(buf, off, struct.pack('<H', pat16) * (nbytes // 2))
            self.pre.append((buf, off, 1, (nbytes, pat16)))

    def src(self, buf, reg, data, poison=POISON):
        assert len(data) == reg.rows * 16, (len(data), reg)
        self.fill(buf, (reg.off - reg.gb) * 16, reg.gb * 16, poison)
        self.preload(buf, reg.off * 16, data)
        self.fill(buf, (reg.off + reg.rows) * 16, reg.ga * 16, poison)

    def dst(self, buf, reg, kind, cols, band=0, ceil=0, used_rows=None,
            sentinel=SENTINEL, extra=b''):
        """Sentinel-fill the destination and its guards; compare all of it.
        `extra` is the mask image of a CHK_SMAX tile (see the docstring)."""
        used = reg.rows if used_rows is None else used_rows
        self.fill(buf, (reg.off - reg.gb) * 16, (reg.gb + reg.rows + reg.ga) * 16, sentinel)
        if reg.gb:
            self.chk.append((CHK_RAW, buf, (reg.off - reg.gb) * 16, reg.gb * 16, 0, 0, 0, b''))
        self.chk.append((kind, buf, reg.off * 16, used * 16, cols, band, ceil, extra))
        tail = reg.rows - used + reg.ga
        if tail:
            self.chk.append((CHK_RAW, buf, (reg.off + used) * 16, tail * 16, 0, 0, 0, b''))

    def emit(self, insn):
        self.prog.append(insn)

    def tile(self, M, N, mx):
        if not mx and M % 16:
            raise ValueError('M not a multiple of 16 needs m_exact')
        self.emit(ConfigTileInsn(M=(M + 15) // 16 - 1, N=N // 16 - 1, K=0,
                                 m_exact=M if mx else 0))

    def op_done(self, cycles):
        self.emit(SyncInsn(resource_mask=0b100))
        self.timeout += cycles

    def finish(self):
        self.emit(HaltInsn())
        with np.errstate(all='ignore'):
            for insn in self.prog:
                self.sim._execute(insn)
        if not self.st.halted:
            raise RuntimeError('golden program did not halt')
        mem = {BUF_ABUF: self.st.abuf, BUF_WBUF: self.st.wbuf,
               BUF_ACCUM: self.st.accum.view(np.uint8)}
        body = struct.pack('<5I', self.opcode, self.M, self.N, self.seed, self.timeout)
        for text in (self.op, self.cls, self.label):
            enc = text.encode('ascii')
            body += struct.pack('<H', len(enc)) + enc
        body += struct.pack('<I', len(self.prog))
        for insn in self.prog:
            body += struct.pack('<Q', int.from_bytes(encode(insn), 'big'))
        parts = [body, struct.pack('<I', len(self.pre))]
        for buf, off, mode, payload in self.pre:
            if mode == 0:
                parts += [struct.pack('<4I', buf, off, 0, len(payload)), payload]
            else:
                parts.append(struct.pack('<5I', buf, off, 1, payload[0], payload[1]))
        regs = self.st.scale_regs.astype('<f2').tobytes()
        nchk = len(self.chk) + 16
        parts.append(struct.pack('<I', nchk))
        for kind, buf, off, nbytes, cols, band, ceil, extra in self.chk:
            exp = bytes(mem[buf][off:off + nbytes])
            assert len(exp) == nbytes
            assert len(extra) == (nbytes if kind == CHK_SMAX else 0)
            if kind == CHK_SMAX:
                e, m = np.frombuffer(exp, '<u2'), np.frombuffer(extra, '<u2')
                # The image has to describe this tile: at least one visible key
                # per tile, +0 expected wherever it says "masked", and a tile
                # flagged exact has to be the image itself.
                if not m.any() or (e[m == 0] != 0).any() or (ceil and exp != extra):
                    raise RuntimeError(f'{self.label}: mask image does not fit the expected tile')
            parts += [struct.pack('<7I', kind, buf, off, nbytes, cols, band, ceil), exp, extra]
        for i in range(16):         # every scale register, written or not
            parts += [struct.pack('<7I', CHK_SREG, i, 0, 2, 0, 0, 0), regs[2 * i:2 * i + 2]]
        rec = b''.join(parts)
        return struct.pack('<I', len(rec)) + rec


def place(case, wants):
    """wants: [(buf, rows)] -> [Region], one random layout per buffer."""
    out = [None] * len(wants)
    for buf in (BUF_ABUF, BUF_WBUF, BUF_ACCUM):
        idx = [i for i, w in enumerate(wants) if w[0] == buf]
        if idx:
            for i, reg in zip(idx, layout(case.rng, BUF_ROWS[buf], [wants[i][1] for i in idx])):
                out[i] = reg
    return out


def build(case, ops):
    """ops: [(wants, emit_fn)].  One shared layout, then each op in order."""
    wants = [w for o in ops for w in o[0]]
    regs = place(case, wants)
    pos = 0
    for want, fn in ops:
        fn(case, regs[pos:pos + len(want)])
        pos += len(want)
    return case


# --------------------------------------------------------------------------
# One R-type operation each.  Region sizes follow the RTL dispatch bounds:
# FP16 tile = M*N/8 rows, INT8 tile = M*N/16, INT32 tile = M*N/4.
# --------------------------------------------------------------------------
def op_vadd(M, N, mx, a, b):
    rows = M * N // 8

    def fn(case, R):
        s1, s2, d = R
        case.src(BUF_ABUF, s1, u16le(a))
        case.src(BUF_ABUF, s2, u16le(b))
        case.dst(BUF_ABUF, d, CHK_FP16, N)
        case.tile(M, N, mx)
        case.emit(VaddFp32Insn(src1_buf=BUF_ABUF, src1_off=s1.off, src2_buf=BUF_ABUF,
                               src2_off=s2.off, dst_buf=BUF_ABUF, dst_off=d.off,
                               sreg=0, flags=1))
        case.op_done(4000 + 24 * M * N)
    return [(BUF_ABUF, rows)] * 3, fn


def op_dequant(M, N, mx, acc, scale):
    def fn(case, R):
        s1, s2, d = R
        case.src(BUF_ACCUM, s1, i32le(acc))
        case.src(BUF_WBUF, s2, u16le(scale))
        case.dst(BUF_ABUF, d, CHK_FP16, N)
        case.tile(M, N, mx)
        case.emit(DequantAccumFp32Insn(src1_buf=BUF_ACCUM, src1_off=s1.off, src2_buf=BUF_WBUF,
                                       src2_off=s2.off, dst_buf=BUF_ABUF, dst_off=d.off,
                                       sreg=0, flags=1))
        case.op_done(4000 + 24 * M * N)
    return [(BUF_ACCUM, M * N // 4), (BUF_WBUF, N // 8), (BUF_ABUF, M * N // 8)], fn


def op_dequant_scaled(M, N, mx, acc, wt, bias, sreg, act_bits=None):
    """act_bits=None: the activation scale is whatever an earlier op wrote."""
    def fn(case, R):
        s1, s2, d = R
        case.src(BUF_ACCUM, s1, i32le(acc))
        case.src(BUF_WBUF, s2, u16le(np.concatenate([wt, bias])))
        case.dst(BUF_ABUF, d, CHK_FP16, N)
        if act_bits is not None:
            case.emit(SetScaleInsn(sreg=sreg, src_mode=0, imm16=int(act_bits)))
        case.tile(M, N, mx)
        case.emit(DequantAccumFp32ScaledInsn(src1_buf=BUF_ACCUM, src1_off=s1.off,
                                             src2_buf=BUF_WBUF, src2_off=s2.off,
                                             dst_buf=BUF_ABUF, dst_off=d.off,
                                             sreg=sreg, flags=1))
        case.op_done(4000 + 24 * M * N)
    return [(BUF_ACCUM, M * N // 4), (BUF_WBUF, N // 4), (BUF_ABUF, M * N // 8)], fn


def op_quant(M, N, mx, x, sreg, scale_bits=None, src_reg=None):
    """src_reg: reuse an already loaded FP16 tile (chain cases)."""
    wants = [(BUF_ABUF, M * N // 16)] + ([] if src_reg is not None else [(BUF_ABUF, M * N // 8)])

    def fn(case, R):
        d = R[0]
        s1 = src_reg if src_reg is not None else R[1]
        if src_reg is None:
            case.src(BUF_ABUF, s1, u16le(x))
        case.dst(BUF_ABUF, d, CHK_I8, N)
        if scale_bits is not None:
            case.emit(SetScaleInsn(sreg=sreg, src_mode=0, imm16=int(scale_bits)))
        case.tile(M, N, mx)
        case.emit(QuantFp32Int8Insn(src1_buf=BUF_ABUF, src1_off=s1.off, src2_buf=BUF_ABUF,
                                    src2_off=0, dst_buf=BUF_ABUF, dst_off=d.off,
                                    sreg=sreg, flags=1))
        case.op_done(4000 + 24 * M * N)
    return wants, fn


def op_layernorm(M, N, mx, x, gamma, beta):
    def fn(case, R):
        s1, s2, d = R
        case.src(BUF_ABUF, s1, u16le(x))
        case.src(BUF_WBUF, s2, u16le(np.concatenate([gamma, beta])))
        case.dst(BUF_ABUF, d, CHK_FP16, N)
        case.tile(M, N, mx)
        case.emit(LayernormFp32Insn(src1_buf=BUF_ABUF, src1_off=s1.off, src2_buf=BUF_WBUF,
                                    src2_off=s2.off, dst_buf=BUF_ABUF, dst_off=d.off,
                                    sreg=0, flags=1))
        case.op_done(8000 + 64 * M * N)
    return [(BUF_ABUF, M * N // 8), (BUF_WBUF, N // 4), (BUF_ABUF, M * N // 8)], fn


def op_gelu(M, N, mx, x, cls):
    def fn(case, R):
        s1, d = R
        case.src(BUF_ABUF, s1, u16le(x))
        case.dst(BUF_ABUF, d, CHK_FP16, N, POLICY_BAND['gelu'], ceiling('gelu', cls))
        case.tile(M, N, mx)
        case.emit(GeluFp32Insn(src1_buf=BUF_ABUF, src1_off=s1.off, src2_buf=BUF_ABUF,
                               src2_off=0, dst_buf=BUF_ABUF, dst_off=d.off, sreg=0, flags=1))
        case.op_done(8000 + 24 * M * N)
    return [(BUF_ABUF, M * N // 8)] * 2, fn


def softmax_mask_image(M, N, mx, qrb, kv, mode):
    """Golden output of this CONFIG_TILE / CONFIG_ATTN context for a tile of
    all-equal keys (all +0): 1/(visible keys) where a key is visible, exactly
    +0 where it is masked.  Its zeros are the masked positions, taken from the
    frozen model's own dispatch instead of a second copy of the mask rule."""
    rows = M * N // 8
    st = MachineState()
    sim = Simulator(st)
    st.abuf[:2 * rows * 16] = bytes(2 * rows * 16)
    with np.errstate(all='ignore'):
        for insn in (ConfigTileInsn(M=(M + 15) // 16 - 1, N=N // 16 - 1, K=0,
                                    m_exact=M if mx else 0),
                     ConfigAttnInsn(query_row_base=qrb, valid_kv_len=kv, mode=mode),
                     MaskedSoftmaxFp32Insn(src1_buf=BUF_ABUF, src1_off=0, src2_buf=BUF_ABUF,
                                           src2_off=0, dst_buf=BUF_ABUF, dst_off=rows,
                                           sreg=0, flags=1)):
            sim._execute(insn)
    return bytes(st.abuf[rows * 16:2 * rows * 16])


def op_softmax(M, N, mx, x, qrb, kv, mode, cls):
    def fn(case, R):
        s1, d = R
        case.src(BUF_ABUF, s1, u16le(x))
        # Last header field of a CHK_SMAX check: 1 = exact by construction.
        case.dst(BUF_ABUF, d, CHK_SMAX, N, 0, 1 if cls == 'const' else 0,
                 sentinel=SENTINEL_NAN,
                 extra=softmax_mask_image(M, N, mx, qrb, kv, mode))
        case.tile(M, N, mx)
        case.emit(ConfigAttnInsn(query_row_base=qrb, valid_kv_len=kv, mode=mode))
        case.emit(MaskedSoftmaxFp32Insn(src1_buf=BUF_ABUF, src1_off=s1.off, src2_buf=BUF_ABUF,
                                        src2_off=0, dst_buf=BUF_ABUF, dst_off=d.off,
                                        sreg=0, flags=1))
        case.op_done(8000 + 96 * M * N)
    return [(BUF_ABUF, M * N // 8)] * 2, fn


def op_max_abs(M, N, mx, x, sreg, keep=None):
    """keep: list that receives the source Region (for chain cases)."""
    def fn(case, R):
        case.src(BUF_ABUF, R[0], u16le(x))
        if keep is not None:
            keep.append(R[0])
        case.tile(M, N, mx)
        case.emit(MaxAbsReduceFp32Insn(src1_buf=BUF_ABUF, src1_off=R[0].off, src2_buf=BUF_ABUF,
                                       src2_off=0, dst_buf=BUF_ABUF, dst_off=0,
                                       sreg=sreg, flags=1))
        case.op_done(4000 + 8 * M * N)
    return [(BUF_ABUF, M * N // 8)], fn


# --------------------------------------------------------------------------
# Value classes.  Element-wise ops take any shape; per-column parameter ops
# (dequant) build column blocks; row-wise ops build one row at a time.
# --------------------------------------------------------------------------
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1

VADD_CLASSES = ('rand', 'rand_small', 'rand_big', 'mixed_mag', 'rawbits', 'tie_mid',
                'ovf_edge', 'zeros', 'subnormal', 'inf_in')
# (a, b) pairs around the FP16 overflow threshold 65520 = 65504 + half an ULP.
_OVF_PAIRS = np.array([
    (0x7BFF, 0x4C00), (0x7BFF, 0x4BFF), (0x7BFF, 0x4C01), (0x7BFF, 0x7BFF),
    (0x7800, 0x77FF), (0x7800, 0x77FE), (0x7BFE, 0x4C00), (0x7BFE, 0x4E00),
    (0x7BFF, 0x4800), (0x7BFF, 0x0001), (0x7BFF, 0xFBFF), (0x7BFF, 0xCC00),
], dtype=np.uint16)


def vadd_data(cls, r, shape):
    if cls == 'rand':
        return fp_uniform(r, shape, 3.0), fp_uniform(r, shape, 3.0)
    if cls == 'rand_small':
        return fp_uniform(r, shape, 0.02), fp_uniform(r, shape, 0.02)
    if cls == 'rand_big':
        return fp_uniform(r, shape, 3.0e4), fp_uniform(r, shape, 3.0e4)
    if cls == 'mixed_mag':
        a, b = fp_uniform(r, shape, 300.0), fp_uniform(r, shape, 0.05)
        swap = r.ints(0, 2, shape) == 1
        return np.where(swap, b, a), np.where(swap, a, b)
    if cls == 'rawbits':
        return fp_rawfinite(r, shape), fp_rawfinite(r, shape)
    if cls == 'tie_mid':
        # b = +-half an ULP of a (exactly, or one b-ULP above / half below):
        # the FP32 sum is an exact FP16 midpoint or sits right next to one.
        ef = r.ints(2, 31, shape)
        a = ((r.ints(0, 2, shape) << 15) | (ef << 10) | r.ints(0, 1024, shape)).astype(np.uint16)
        k = r.pick([1.0, 1.0, 1.0, 1.0 + 2.0 ** -10, 1.0 - 2.0 ** -11], shape)
        return a, f16(r.sign(shape) * np.ldexp(1.0, ef - 26) * k)
    if cls == 'ovf_edge':
        pair = _OVF_PAIRS[r.ints(0, len(_OVF_PAIRS), shape)]
        flip = (r.ints(0, 2, shape) << 15).astype(np.uint16)
        a, b = pair[..., 0] ^ flip, pair[..., 1] ^ flip
        swap = r.ints(0, 2, shape) == 1
        return np.where(swap, b, a), np.where(swap, a, b)
    if cls == 'zeros':
        # (+0,+0) (-0,-0) (+0,-0) (-0,+0) (x,-x) (+-0,x)
        x = fp_rawfinite(r, shape)
        z = r.pick(np.array([0, 0x8000], np.uint16), shape)
        kind = r.ints(0, 6, shape)
        za = np.array([0, 0x8000, 0, 0x8000], np.uint16)[np.minimum(kind, 3)]
        zb = np.array([0, 0x8000, 0x8000, 0], np.uint16)[np.minimum(kind, 3)]
        a = np.where(kind < 4, za, np.where(kind == 4, x, z)).astype(np.uint16)
        b = np.where(kind < 4, zb, np.where(kind == 4, x ^ np.uint16(0x8000), x)).astype(np.uint16)
        return a, b
    if cls == 'subnormal':
        return fp_subnormal(r, shape), fp_subnormal(r, shape)
    if cls == 'inf_in':
        # Inf + finite and Inf + same-signed Inf only: Inf - Inf (NaN) is not
        # generated because the NaN encoding is host-dependent.
        a = r.pick(np.array([0x7C00, 0xFC00], np.uint16), shape)
        kind = r.ints(0, 3, shape)
        b = np.where(kind == 0, fp_rawfinite(r, shape),
                     np.where(kind == 1, a, r.pick(np.array([0, 0x8000], np.uint16), shape))
                     ).astype(np.uint16)
        swap = r.ints(0, 2, shape) == 1
        return np.where(swap, b, a), np.where(swap, a, b)
    raise KeyError(cls)


def _odd12(r, shape):
    """Odd 12-bit integers 2049..4095: one bit more than an FP16 mantissa."""
    return r.ints(1024, 2048, shape) * 2 + 1


def exact24(r, shape):
    """Full-range INT32 that converts to FP32 exactly: 24 significant bits."""
    return ((r.ints(0, 1 << 24, shape) << r.ints(0, 8, shape))
            * r.sign(shape).astype(np.int64))


I32_EXACT_MAX = 0x7FFFFF80              # largest INT32 that FP32 holds exactly
# Every class except 'i32_inexact' keeps INT32 -> FP32 exact (|acc| < 2^24 or
# 24 significant bits), so the FP32 multiply / add and the FP16 cast are the
# only rounding steps under test there.
DEQ_CLASSES = ('rand', 'small_acc', 'big_acc', 'tie_mid', 'zero_sub', 'ovf')
_I32_SPECIALS = np.array([
    I32_MAX, I32_MIN + 1, (1 << 24) + 1, -((1 << 24) + 1), (1 << 24) + 3,
    (1 << 25) + 2, (1 << 25) + 6, (1 << 31) - 64, (1 << 31) - 65,
    (1 << 30) + 32, -((1 << 30) + 32)], dtype=np.int64)


def i32_inexact(r, M, nc):
    """|acc| >= 2^24 with low bits set: INT32 -> FP32 must round.

    Even columns: (odd 12-bit << s) + d, s >= 13, with a power-of-two scale,
    so the correctly converted value sits on or next to an FP16 midpoint.
    Odd columns: arbitrary full-range INT32 with an ordinary scale.
    """
    shape = (M, nc)
    s = r.ints(13, 20, nc)
    acc = ((_odd12(r, shape) << s[None, :]) + r.ints(-3, 4, shape)) * r.sign(shape).astype(np.int64)
    special = r.ints(0, 8, shape) == 0
    acc[special] = r.pick(_I32_SPECIALS, shape)[special]
    t = (s - 13) + r.ints(0, 15, nc) % (15 - (s - 13))
    scale = np.ldexp(1.0, t - s - 11)
    odd = np.arange(nc) % 2 == 1
    full = (r.raw(shape) & np.uint64(0xFFFFFFFF)).astype(np.int64) + I32_MIN
    acc[:, odd] = full[:, odd]
    scale[odd] = (r.uniform(1e-6, 3e-5, nc) * r.sign(nc))[odd]
    return acc, scale


def deq_cols(cls, r, M, nc):
    """-> (acc int64 [M, nc], scale FP16 bits [nc])."""
    shape = (M, nc)
    if cls == 'rand':
        return (r.ints(-(1 << 20), 1 << 20, shape),
                f16(r.uniform(1e-3, 5e-2, nc) * r.pick([1.0, 1.0, 1.0, -1.0], nc)))
    if cls == 'small_acc':
        return r.ints(-300, 301, shape), f16(r.uniform(0.01, 2.0, nc) * r.sign(nc))
    if cls == 'big_acc':                # full-range magnitudes: the FP32 product rounds
        return exact24(r, shape), f16(r.uniform(1e-6, 3e-5, nc) * r.sign(nc))
    if cls == 'i32_inexact':
        acc, scale = i32_inexact(r, M, nc)
        return acc, f16(scale)
    if cls == 'tie_mid':                # exact FP16 midpoints (odd 12-bit significand)
        s = r.ints(0, 13, nc)
        acc = (_odd12(r, shape) << s[None, :]) * r.sign(shape).astype(np.int64)
        near = (r.ints(0, 4, shape) == 0) & (s[None, :] >= 1)
        acc[near] += r.pick(np.array([-1, 1]), shape)[near]
        k = np.maximum(r.ints(-14, 15, nc) - 11 - s, -24)
        return acc, f16(np.ldexp(1.0, k) * r.sign(nc))
    if cls == 'zero_sub':
        acc = r.pick(np.array([0, 0, 1, -1, 1023, -1023, 77777, -(1 << 20), I32_MIN, I32_EXACT_MAX]),
                     shape)
        return acc, r.pick(np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x83FF, 0x0200],
                                    np.uint16), nc)
    if cls == 'ovf':                    # |acc * scale| around 65520 and far above
        base = r.pick([1.0, 2.0, 0.5, 1000.0, 65504.0, -1.0, -8.0], nc)
        acc = (np.rint(65520.0 / np.abs(base))[None, :] + r.ints(-2, 3, shape)).astype(np.int64)
        acc *= r.sign(shape).astype(np.int64)
        huge = r.ints(0, 6, shape) == 0
        acc[huge] = r.pick(np.array([I32_EXACT_MAX, I32_MIN, 1 << 28, -(1 << 28)]), shape)[huge]
        return acc, f16(base)
    raise KeyError(cls)


DEQS_CLASSES = ('rand', 'big_acc', 'tie_mid', 'cancel', 'zero_sub', 'ovf')
DEQS_ACT = {
    'pow2': f16([1.0, 2.0 ** -4, 2.0 ** -12, -(2.0 ** -3)]),
    'real': f16([0.0123, 0.37 / 127, 3.1 / 127, 24.0 / 127]),
    'edge': np.array([0x0000, 0x0001, 0x03FF, 0x7BFF, 0xFBFF], np.uint16),
}
NEG_ZERO = 0x8000                       # activation scale of class 'neg_zero_act'


def deqs_cols(cls, r, M, nc, act_bits):
    """-> (acc int64 [M, nc], weight scale bits [nc], bias bits [nc])."""
    shape = (M, nc)
    act = float(f16_val(act_bits))
    if cls == 'rand':
        return (r.ints(-(1 << 18), 1 << 18, shape),
                f16(r.uniform(1e-3, 3e-2, nc) * r.pick([1.0, 1.0, 1.0, -1.0], nc)),
                fp_uniform(r, nc, 0.2))
    if cls == 'big_acc':
        return exact24(r, shape), f16(r.uniform(1e-6, 3e-5, nc) * r.sign(nc)), fp_uniform(r, nc, 1000.0)
    if cls == 'i32_inexact':
        acc, scale = i32_inexact(r, M, nc)
        return acc, f16(scale), r.pick(np.array([0x0000, 0x8000, 0x3C00, 0xC500, 0x0001], np.uint16), nc)
    if cls == 'tie_mid':
        # Left half: normal-range FP16 midpoints.  Right half: odd * 2^-25,
        # i.e. midpoints between adjacent FP16 subnormals.  Exact when the
        # activation scale is a power of two; near-midpoints otherwise.
        la = int(np.round(np.log2(abs(act)))) if act != 0.0 else 0
        s = r.ints(0, 13, nc)
        acc = (_odd12(r, shape) << s[None, :]) * r.sign(shape).astype(np.int64)
        k = np.clip(r.ints(-14, 15, nc) - 11 - s - la, -24, 15)
        sub = np.arange(nc) >= (nc + 1) // 2
        acc[:, sub] = ((r.ints(0, 1024, shape) * 2 + 1) * r.sign(shape).astype(np.int64))[:, sub]
        k[sub] = np.clip(-25 - la, -24, 15)
        bias = r.pick(np.array([0x0000, 0x8000, 0x0000, 0x8000, 0x0001, 0x8001], np.uint16), nc)
        return acc, f16(np.ldexp(1.0, k) * r.sign(nc)), bias
    if cls == 'cancel':                 # bias ~ -(acc * wt * act): heavy cancellation
        col = r.ints(-(1 << 18), 1 << 18, nc)
        wt = f16(r.uniform(1e-3, 3e-2, nc))
        with np.errstate(all='ignore'):
            prod = col.astype(np.float32) * f16_val(wt).astype(np.float32) * np.float32(act)
        return col[None, :] + r.ints(-2, 3, shape), wt, f16(-prod.astype(np.float64))
    if cls == 'zero_sub':
        return (r.pick(np.array([0, 0, 1, -1, 1023, -5, 1 << 20]), shape),
                r.pick(np.array([0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00], np.uint16), nc),
                r.pick(np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x0400, 0x8400], np.uint16), nc))
    if cls == 'ovf':
        base = r.pick([1.0, 2.0, 0.5, 1000.0, 65504.0, -1.0], nc)
        denom = np.abs(base) * max(abs(act), 2.0 ** -24)
        # (kept below 2^24: with a tiny activation scale the product then
        # simply does not reach the overflow threshold)
        acc = (np.clip(np.rint(65520.0 / denom), 0, (1 << 24) - 8).astype(np.int64)[None, :]
               + r.ints(-2, 3, shape))
        acc *= r.sign(shape).astype(np.int64)
        return acc, f16(base), r.pick(np.array([0x0000, 0x4C00, 0xCC00, 0x7BFF, 0xFBFF, 0x4800],
                                               np.uint16), nc)
    raise KeyError(cls)


def col_blocks(classes, N, rot):
    """Column j -> class: equal blocks, at least 4 columns each."""
    nb = min(len(classes), N // 4)
    return [classes[(j * nb // N + rot) % len(classes)] for j in range(N)]


def by_blocks(names, fn):
    """Run fn(class, column_count) per run of equal names; hstack the parts."""
    parts, start = [], 0
    for j in range(1, len(names) + 1):
        if j == len(names) or names[j] != names[start]:
            parts.append(fn(names[start], j - start))
            start = j
    return [np.concatenate([p[i] for p in parts], axis=-1) for i in range(len(parts[0]))]


# QUANT: the scale is one register, so a class fixes the scale family and the
# element patterns are laid out relative to that scale.
QUANT_CLASSES = {
    'pow2': (f16([1.0, 0.5, 2.0, 16.0, 2.0 ** -5, 0.25, 64.0]),
             ('tie', 'near', 'clamp', 'rand', 'int', 'zero_sub')),
    'neg_pow2': (f16([-1.0, -4.0, -0.5]), ('tie', 'near', 'clamp', 'rand', 'int', 'zero_sub')),
    'real': (f16([37.0, 127 / 0.61, 127 / 3.3, 127 / 17.0, 127 / 55.0, 127 / 0.0199]),
             ('rand', 'near', 'clamp', 'raw', 'huge', 'zero_sub', 'tie')),
    'tiny_scale': (np.array([0x0000, 0x8000, 0x0001, 0x03FF, 0x0400], np.uint16),
                   ('raw', 'huge', 'zero_sub', 'rand')),
    # |scale| up to 65504 with |x| < 32768, so |x * scale| stays below 2^31.
    'big_scale': (np.array([0x7BFF, 0xFBFF, 0x7800, 0x7BFE], np.uint16),
                  ('raw_lt32k', 'tie', 'zero_sub', 'near', 'rand')),
    # Non-finite contract (golden: NaN -> 0, +-Inf saturate): Inf inputs.
    'inf_in': (f16([1.0, 37.0, -2.0, 0.0]), ('inf', 'rand', 'raw', 'inf', 'zero_sub')),
    # --- one class per divergence this gate found (fixed; kept asserted) ---
    # nan_in: a NaN input gives 0 (the DPI build used to load it as +-Inf and
    # saturate).  huge_product: |x * scale| >= 2^31 saturates with the sign of
    # the product (the DPI build's rounding helper used to wrap).
    # nonfinite_scale: S[sreg] = +-Inf / NaN gives Inf -> saturate, NaN -> 0
    # (all builds used to decode exponent 31 as +-65504).
    'nan_in': (f16([1.0, 37.0, -2.0, 0.0]), ('nan', 'rand', 'nan', 'zero_sub')),
    'huge_product': (np.array([0x7BFF, 0xFBFF], np.uint16), ('raw_ge32800', 'raw_lt32k')),
    'nonfinite_scale': (np.array([0x7C00, 0xFC00, 0x7E00], np.uint16),
                        ('rand', 'zero_sub', 'raw', 'huge')),
}


def quant_data(r, M, N, scale_bits, subs, rot):
    s = float(f16_val(scale_bits))
    inv = 1.0 / s if (s != 0.0 and np.isfinite(s)) else 1.0
    n = M * N
    which = (np.arange(n) + rot) % len(subs)
    out = np.zeros(n, np.uint16)
    for i, sub in enumerate(subs):
        cnt = int(np.count_nonzero(which == i))
        if sub == 'tie':                # k + 0.5 exactly when the scale is a power of two
            v = f16((r.ints(-131, 131, cnt) + 0.5) * inv)
        elif sub == 'near':
            v = f16((r.ints(-131, 131, cnt) + 0.5) * inv * r.pick([1 + 2.0 ** -9, 1 - 2.0 ** -9], cnt))
        elif sub == 'clamp':
            v = f16(r.pick([126.5, 127.0, 127.25, 127.5, 127.75, 128.0, 128.5, 129.0, 129.5,
                            300.0, 1e4], cnt) * r.sign(cnt) * inv)
        elif sub == 'rand':
            v = f16(r.uniform(-140.0, 140.0, cnt) * inv)
        elif sub == 'int':
            v = f16(r.ints(-130, 131, cnt) * inv)
        elif sub == 'zero_sub':
            v = fp_subnormal(r, cnt)
        elif sub == 'huge':
            v = r.pick(np.array([0x7BFF, 0xFBFF, 0x7800, 0xF800, 0x7BFE, 0x6000, 0xE000], np.uint16), cnt)
        elif sub == 'raw':
            v = fp_rawfinite(r, cnt)
        elif sub == 'raw_lt32k':        # any finite |x| < 32768
            v = fp_rawfinite(r, cnt)
            v[(v & 0x7C00) == 0x7800] &= 0xF3FF
        elif sub == 'raw_ge32800':      # 32800 <= |x| <= 65504
            v = (r.ints(0x7801, 0x7C00, cnt) | (r.ints(0, 2, cnt) << 15)).astype(np.uint16)
        elif sub == 'inf':
            v = r.pick(np.array([0x7C00, 0xFC00], np.uint16), cnt)
        elif sub == 'nan':
            v = r.pick(np.array([0x7E00, 0xFE00, 0x7C01, 0xFDFF, 0x7FFF], np.uint16), cnt)
        else:
            raise KeyError(sub)
        out[which == i] = v
    return out.reshape(M, N)


GELU_CLASSES = ('core6', 'core3', 'core1', 'small', 'pos_big', 'neg_tail', 'neg_sat',
                'rawbits', 'zeros_sub', 'extreme')


def gelu_data(cls, r, shape):
    if cls == 'core6':
        return fp_uniform(r, shape, 6.0)
    if cls == 'core3':
        return fp_uniform(r, shape, 3.0)
    if cls == 'core1':
        return fp_uniform(r, shape, 1.0)
    if cls == 'small':
        return fp_uniform(r, shape, 0.01)
    if cls == 'pos_big':
        return f16(r.uniform(6.0, 200.0, shape))
    if cls == 'neg_tail':               # 1 + tanh() cancels: the golden itself is coarse here
        return f16(r.uniform(-12.0, -3.0, shape))
    if cls == 'neg_sat':
        return f16(r.uniform(-2000.0, -12.0, shape))
    if cls == 'rawbits':
        return fp_rawfinite(r, shape)
    if cls == 'zeros_sub':
        return fp_subnormal(r, shape)
    if cls == 'extreme':
        pos = np.array([0x4800, 0x48FF, 0x4900, 0x4901, 0x496E, 0x496F, 0x4970, 0x4A00, 0x5000,
                        0x5400, 0x5800, 0x6000, 0x6800, 0x7000, 0x7800, 0x7BFF, 0x7BFE], np.uint16)
        return r.pick(pos, shape) | (r.ints(0, 2, shape) << 15).astype(np.uint16)
    raise KeyError(cls)


LN_ROW_CLASSES = ('normal', 'normal_small', 'normal_big', 'near_const', 'tiny_var',
                  'cancellation', 'wide', 'extrema', 'const', 'subnormal', 'rawbits', 'onehot')
LN_PARAM_KINDS = ('typ', 'signed', 'wide', 'ovf', 'zero_gamma')


def ln_row(cls, r, N):
    if cls == 'normal':
        return fp_uniform(r, N, 2.0)
    if cls == 'normal_small':
        return fp_uniform(r, N, 0.05)
    if cls == 'normal_big':
        return fp_uniform(r, N, 3000.0)
    if cls == 'near_const':             # variance ~1e-7..1e-5: the 1e-5 epsilon dominates
        c = float(r.pick([1.0, -3.0, 0.25, 2.5], 1)[0])
        return f16(c * (1.0 + r.ints(-2, 3, N) / 1024.0))
    if cls == 'tiny_var':
        return f16(r.uniform(-0.003, 0.003, N) + float(r.pick([0.0, 0.5, -0.125], 1)[0]))
    if cls == 'cancellation':
        return f16(np.roll(np.resize([4096., .001, -4096., -.0003, 1., -.1, -1., .09], N), r.int(0, 8)))
    if cls == 'wide':
        return f16(r.uniform(-1.0, 1.0, N) * np.exp2(r.ints(-20, 15, N)))
    if cls == 'extrema':
        return f16(np.roll(np.resize([65504., -65504., 0., 2.0 ** -24], N), r.int(0, 4)))
    if cls == 'const':                  # zero variance
        return np.full(N, r.pick(np.array([0x0000, 0x8000, 0x3E00, 0xFBFF, 0x0001, 0x4500], np.uint16), 1)[0],
                       np.uint16)
    if cls == 'subnormal':
        return fp_subnormal(r, N)
    if cls == 'rawbits':
        return fp_rawfinite(r, N)
    if cls == 'onehot':
        x = fp_uniform(r, N, 0.001)
        x[r.int(0, N)] = f16(float(r.pick([40.0, -900.0, 65504.0], 1)[0]))
        return x
    raise KeyError(cls)


def ln_params(kind, r, N):
    if kind == 'typ':
        return f16(1.0 + r.uniform(-0.3, 0.3, N)), fp_uniform(r, N, 0.5)
    if kind == 'signed':
        return (f16(r.pick([1.0, -1.0, 0.5, -2.0], N)),
                r.pick(np.array([0x0000, 0x8000, 0x2000, 0xA000], np.uint16), N))
    if kind == 'wide':
        return f16(r.uniform(-30.0, 30.0, N) * np.exp2(r.ints(-8, 4, N))), fp_uniform(r, N, 100.0)
    if kind == 'ovf':                   # FP16 overflow of norm * gamma + beta
        return f16(r.pick([3.0e4, -3.0e4, 6.0e4, 2.0e3, -6.5e4], N)), fp_uniform(r, N, 6.0e4)
    if kind == 'zero_gamma':
        return r.pick(np.array([0x0000, 0x8000], np.uint16), N), fp_rawfinite(r, N)
    raise KeyError(kind)


SM_CLASSES = ('const', 'u8', 'u1', 'u30', 'onehot', 'two_peak', 'raw', 'neg_big',
              'zeros_sub', 'underflow', 'poison_nf')


def sm_tile(cls, r, M, N, qrb, kv):
    """FP16 bits [M, N].  `keep` only shapes the stimulus (where the masked
    columns start); the expected output still comes from the golden model."""
    keep = np.minimum(np.arange(M) + qrb, kv - 1)
    vis = np.arange(N)[None, :] <= keep[:, None]
    shape = (M, N)
    if cls == 'const':
        # Every visible key equal -> the result is exactly 1/(visible count)
        # on any correct implementation, so these tiles are asserted bit-exactly
        # in every --softmax-mode and pin the mask geometry at the visible
        # positions.  Masked keys hold large finite values that must be ignored.
        c = r.pick(np.array([0x0000, 0x8000, 0x3E00, 0xC740, 0x7BFF, 0xFBFF, 0x0001], np.uint16), (M, 1))
        return np.where(vis, c, r.pick(np.array([0x7BFF, 0x7BFF, 0x7000, 0xFBFF, 0x4900], np.uint16), shape))
    if cls == 'u8':
        return fp_uniform(r, shape, 8.0)
    if cls == 'u1':
        return fp_uniform(r, shape, 1.0)
    if cls == 'u30':
        return fp_uniform(r, shape, 30.0)
    if cls == 'onehot':
        x = fp_uniform(r, shape, 1.0)
        x[np.arange(M), r.ints(0, 1 << 30, M) % (keep + 1)] = f16(40.0)
        return x
    if cls == 'two_peak':
        x = fp_uniform(r, shape, 2.0)
        for _ in range(2):
            x[np.arange(M), r.ints(0, 1 << 30, M) % (keep + 1)] = f16(11.0)
        return x
    if cls == 'raw':
        return fp_rawfinite(r, shape)
    if cls == 'neg_big':
        x = f16(r.uniform(-65504.0, -60000.0, shape))
        x[np.arange(M), r.ints(0, 1 << 30, M) % (keep + 1)] = 0
        return x
    if cls == 'zeros_sub':
        return fp_subnormal(r, shape)
    if cls == 'underflow':              # results run from normal through subnormal to 0
        x = f16(r.uniform(-19.0, 0.0, shape))
        x[np.arange(M), r.ints(0, 1 << 30, M) % (keep + 1)] = 0
        return x
    if cls == 'poison_nf':              # non-finite values in the MASKED keys only
        return np.where(vis, fp_uniform(r, shape, 8.0),
                        r.pick(np.array([0x7C00, 0xFC00, 0x7E00, 0xFFFF, 0x7BFF], np.uint16), shape))
    raise KeyError(cls)


def sm_masks(M, N):
    """Legal CONFIG_ATTN contexts: mode 2 needs valid_kv_len == N, modes 1/3
    need valid_kv_len <= N; valid_kv_len == 0 and mode 0 fault."""
    out = [(0, N, 3), (0, N, 2), (0, N, 1), (1, N, 2), (N // 2, N, 3), (N - 1, N, 1),
           (N + 5, N, 3), (4095, N, 2), (7, N, 1)]
    for kv in (1, 2, N // 2, N - 1, N - 3):
        out += [(0, kv, 3), (max(kv - 2, 0), kv, 1), (kv + 3, kv, 3)]
    return out


MAR_CLASSES = ('rawmax', 'rand_mag', 'eps_edge', 'pos_sweep', 'extreme', 'dup_max', 'inf_in')


def mar_tile(cls, r, M, N):
    n = M * N
    if cls == 'rawmax':                 # an arbitrary FP16 magnitude as the maximum
        top = r.int(1, 0x7C00)
        x = (r.ints(0, top + 1, n) | (r.ints(0, 2, n) << 15)).astype(np.uint16)
        x[r.int(0, n)] = top | (r.int(0, 2) << 15)
    elif cls == 'rand_mag':
        x = fp_uniform(r, n, float(r.pick([1e-3, 0.01, 1.0, 9.0, 1000.0, 6.0e4], 1)[0]))
    elif cls == 'eps_edge':             # around the 2^-9 clamp (0x1800)
        top = int(r.pick(np.array([0x0000, 0x0001, 0x03FF, 0x0400, 0x17FF, 0x1800, 0x1801, 0x1C00]), 1)[0])
        x = (r.ints(0, top + 1, n) | (r.ints(0, 2, n) << 15)).astype(np.uint16)
        x[r.int(0, n)] = top | (r.int(0, 2) << 15)
    elif cls == 'pos_sweep':            # the maximum at chunk / row / tile boundaries
        x = fp_uniform(r, n, 0.5)
        spots = [0, 7, 8, 15, N - 1, N, n - 1, (M - 1) * N, n - 8, r.int(0, n)]
        x[min(spots[r.int(0, len(spots))], n - 1)] = f16(float(r.uniform(3.0, 900.0, 1)[0]) * float(r.sign(1)[0]))
    elif cls == 'extreme':
        x = fp_rawfinite(r, n)
        x[r.int(0, n)] = int(r.pick(np.array([0x7BFF, 0xFBFF, 0x7BFE, 0xF800]), 1)[0])
    elif cls == 'dup_max':
        x = fp_uniform(r, n, 2.0)
        x[r.ints(0, n, 5)] = np.array([0x4633, 0xC633, 0x4633, 0xC633, 0x4633], np.uint16)
    elif cls == 'inf_in':               # golden clamps to 65504 * 127 / 2
        x = fp_uniform(r, n, 50.0)
        x[r.int(0, n)] = int(r.pick(np.array([0x7C00, 0xFC00]), 1)[0])
    else:
        raise KeyError(cls)
    return x.reshape(M, N)


# --------------------------------------------------------------------------
# Case builders
# --------------------------------------------------------------------------
def mk_vadd(cls, M, N, mx, seed):
    c = Case('vadd', cls, M, N, seed, '/mx' if mx else '')
    if cls == 'mix':                    # element-wise op: classes interleaved per element
        names = [k for k in VADD_CLASSES if k != 'inf_in']
        which = (np.arange(M * N) + seed) % len(names)
        a = np.zeros(M * N, np.uint16)
        b = np.zeros(M * N, np.uint16)
        for i, k in enumerate(names):
            a[which == i], b[which == i] = vadd_data(k, c.rng, int(np.count_nonzero(which == i)))
    else:
        a, b = vadd_data(cls, c.rng, (M, N))
    return build(c, [op_vadd(M, N, mx, a, b)])


def mk_dequant(cls, M, N, mx, seed):
    c = Case('dequant', cls, M, N, seed, '/mx' if mx else '')
    names = col_blocks(DEQ_CLASSES, N, seed) if cls == 'mix' else [cls] * N
    acc, scale = by_blocks(names, lambda k, nc: deq_cols(k, c.rng, M, nc))
    return build(c, [op_dequant(M, N, mx, acc, scale)])


def mk_dequant_scaled(cls, M, N, mx, seed):
    kind = ('pow2', 'real', 'edge')[seed % 3]
    r0 = Rng('deqs-act', cls, M, N, seed)
    act = NEG_ZERO if cls == 'neg_zero_act' else int(r0.pick(DEQS_ACT[kind], 1)[0])
    c = Case('dequant_scaled', cls, M, N, seed, f'/act{act:04x}' + ('/mx' if mx else ''))
    names = (col_blocks(DEQS_CLASSES, N, seed) if cls == 'mix' else
             col_blocks(('zero_sub', 'rand', 'tie_mid'), N, seed) if cls == 'neg_zero_act' else
             [cls] * N)
    acc, wt, bias = by_blocks(names, lambda k, nc: deqs_cols(k, c.rng, M, nc, act))
    return build(c, [op_dequant_scaled(M, N, mx, acc, wt, bias, c.rng.int(0, 16), act)])


def mk_quant(cls, M, N, mx, seed):
    scales, subs = QUANT_CLASSES[cls]
    scale = int(scales[seed % len(scales)])
    c = Case('quant', cls, M, N, seed, f'/sc{scale:04x}' + ('/mx' if mx else ''))
    x = quant_data(c.rng, M, N, scale, subs, seed)
    return build(c, [op_quant(M, N, mx, x, c.rng.int(0, 16), scale)])


def mk_gelu(cls, M, N, mx, seed):
    c = Case('gelu', cls, M, N, seed, '/mx' if mx else '')
    if cls == 'exhaustive':
        # GELU is element-wise, so its whole finite input domain fits in two
        # tiles: seed 0 = every non-negative finite FP16, seed 1 = every
        # negative one (31 x 1024 = 31744 = 0x7C00 values each).
        assert M * N == 0x7C00 and seed in (0, 1)
        x = (np.arange(0x7C00, dtype=np.uint16) | np.uint16(seed << 15)).reshape(M, N)
    else:
        x = gelu_data(cls, c.rng, (M, N))
    return build(c, [op_gelu(M, N, mx, x, cls)])


def mk_layernorm(cls, M, N, mx, seed):
    """cls = a row class (every row) or 'rowmix' (classes rotate per row)."""
    kind = LN_PARAM_KINDS[seed % len(LN_PARAM_KINDS)]
    c = Case('layernorm', cls, M, N, seed, f'/{kind}' + ('/mx' if mx else ''))
    rows = [LN_ROW_CLASSES[(i + seed) % len(LN_ROW_CLASSES)] if cls == 'rowmix' else cls
            for i in range(M)]
    x = np.stack([ln_row(k, c.rng, N) for k in rows])
    gamma, beta = ln_params(kind, c.rng, N)
    return build(c, [op_layernorm(M, N, mx, x, gamma, beta)])


def mk_softmax(cls, M, N, mx, seed, mask):
    qrb, kv, mode = mask
    c = Case('masked_softmax', cls, M, N, seed, f'/q{qrb}k{kv}m{mode}' + ('/mx' if mx else ''))
    return build(c, [op_softmax(M, N, mx, sm_tile(cls, c.rng, M, N, qrb, kv), qrb, kv, mode, cls)])


def mk_max_abs(cls, M, N, mx, seed):
    c = Case('max_abs_reduce', cls, M, N, seed, '/mx' if mx else '')
    return build(c, [op_max_abs(M, N, mx, mar_tile(cls, c.rng, M, N), c.rng.int(0, 15))])


def mk_chain(kind, M, N, mx, seed):
    """Multi-op programs: scale-register visibility across SYNC, and state
    carried from one op / shape into the next inside one simulation."""
    c = Case('chain', kind, M, N, seed, '/mx' if mx else '')
    r = c.rng
    x = mar_tile(('rand_mag', 'rawmax', 'pos_sweep')[seed % 3], r, M, N)
    s = r.int(0, 15)
    held = []
    if kind == 'mar_mar':               # two reductions, two register pairs
        s2 = (s + 2 + r.int(0, 11)) % 15
        ops = [op_max_abs(M, N, mx, x, s), op_max_abs(M, N, mx, mar_tile('rawmax', r, M, N), s2)]
    elif kind == 'mar_quant':           # 0x1F -> SYNC -> 0x18 reads S[s]
        ops = [op_max_abs(M, N, mx, x, s, held), None]
    elif kind == 'mar_quant_deqs':      # ... -> 0x1E reads S[s+1]
        acc, wt, bias = deqs_cols('rand', r, M, N, 0x3C00)
        ops = [op_max_abs(M, N, mx, x, s, held), None,
               op_dequant_scaled(M, N, mx, acc, wt, bias, s + 1)]
    elif kind == 'seq':                 # wide op, then narrow ops on stale row buffers
        n2 = 16 if N > 16 else 64
        a, b = vadd_data('rand', r, (M, N))
        a2, b2 = vadd_data('tie_mid', r, (1, n2))
        acc, sc = deq_cols('rand', r, 1, n2)
        g, be = ln_params('typ', r, n2)
        xs = sm_tile('const', r, 3, n2, 1, n2)
        ops = [op_vadd(M, N, mx, a, b),
               op_layernorm(1, n2, True, ln_row('normal', r, n2)[None, :], g, be),
               op_vadd(1, n2, True, a2, b2),
               op_softmax(3, n2, True, xs, 1, n2, 3, 'const'),
               op_dequant(1, n2, True, acc, sc),
               op_quant(1, n2, True, quant_data(r, 1, n2, 0x3C00, ('tie', 'rand', 'clamp'), seed),
                        r.int(0, 16), 0x3C00),
               op_max_abs(1, n2, True, mar_tile('rawmax', r, 1, n2), s)]
    else:
        raise KeyError(kind)
    if None in ops:                     # the quantizer reads the tile 0x1F reduced
        class _Late:                    # resolved once the source region is placed
            pass
        wants_q = [(BUF_ABUF, M * N // 16)]

        def fn_q(case, R, _M=M, _N=N):
            _, fn = op_quant(_M, _N, mx, None, s, None, src_reg=held[0])
            fn(case, R)
        ops[ops.index(None)] = (wants_q, fn_q)
    return build(c, ops)


# --------------------------------------------------------------------------
# The plan: which (class, shape, seed) cases exist.
# --------------------------------------------------------------------------
def shapes(max_elems):
    """[(M, N, m_exact?)] for one op whose largest legal tile is max_elems."""
    out = []
    for N in NS:
        out.append((1, N, True))
        for M in (16, 32):
            if M * N <= max_elems:
                out.append((M, N, False))
    out += [(5, 64, True), (17, 16, True), (16, 64, True)]     # exact-row extras
    return out


def reps(M, N, small, mid, big):
    return small if M * N <= 2048 else mid if M * N <= 8192 else big


SMALL = ((1, 16, True), (1, 64, True), (16, 16, False))

# Largest tile each op can address (RTL dispatch bound == golden buffer sizes):
#   ACCUM source (0x17/0x1E): M*N/4 rows <= 4096          -> M*N <= 16384
#   VADD: three FP16 tiles in ABUF, 3*M*N/8 <= 8192        -> M*N <= 21845
#   LN / GELU / softmax: two FP16 tiles, 2*M*N/8 <= 8192   -> M*N <= 32768
#   QUANT: FP16 + INT8 tile, 3*M*N/16 <= 8192              -> M*N <= 43690
#   MAX_ABS: one FP16 tile                                 -> M*N <= 65536
MAX_ELEMS = {'vadd': 21845, 'dequant': 16384, 'dequant_scaled': 16384, 'quant': 43690,
             'layernorm': 32768, 'gelu': 32768, 'masked_softmax': 32768,
             'max_abs_reduce': 65536}


def plan():
    cases = []
    add = cases.append

    for cls in VADD_CLASSES:
        for M, N, mx in SMALL:
            for seed in range(2):
                add((mk_vadd, cls, M, N, mx, seed))
    for M, N, mx in shapes(MAX_ELEMS['vadd']):
        for seed in range(reps(M, N, 3, 2, 2)):
            add((mk_vadd, 'mix', M, N, mx, seed))

    for name, mk, classes in (('dequant', mk_dequant, DEQ_CLASSES),
                              ('dequant_scaled', mk_dequant_scaled, DEQS_CLASSES)):
        for cls in tuple(classes) + DEQ_EXTRA_CLASSES[name]:
            for M, N, mx in SMALL:
                for seed in range(3):
                    add((mk, cls, M, N, mx, seed))
        for M, N, mx in shapes(MAX_ELEMS[name]):
            for seed in range(reps(M, N, 3, 2, 2)):
                add((mk, 'mix', M, N, mx, seed))

    for cls in QUANT_CLASSES:
        for M, N, mx in SMALL + ((1, 128, True),):
            for seed in range(len(QUANT_CLASSES[cls][0])):
                add((mk_quant, cls, M, N, mx, seed))
    for i, (M, N, mx) in enumerate(shapes(MAX_ELEMS['quant'])):
        for seed in range(reps(M, N, 3, 2, 2)):
            add((mk_quant, ('pow2', 'real', 'neg_pow2', 'tiny_scale', 'big_scale')[(i + seed) % 5],
                 M, N, mx, seed + 20))

    for cls in GELU_CLASSES:
        for M, N, mx in SMALL + ((1, 1024, True),):
            for seed in range(2):
                add((mk_gelu, cls, M, N, mx, seed))
    for i, (M, N, mx) in enumerate(shapes(MAX_ELEMS['gelu'])):
        for seed in range(reps(M, N, 3, 2, 2)):
            add((mk_gelu, GELU_CLASSES[(i + 3 * seed) % len(GELU_CLASSES)], M, N, mx, seed + 20))
    for seed in (0, 1):
        add((mk_gelu, 'exhaustive', 31, 1024, True, seed))

    # test_ln_quality already sweeps every width at one row; this adds the
    # multi-row tiles, parameter kinds and offsets it lacks.
    for cls in LN_ROW_CLASSES:
        for N in (16, 128, 1024):
            add((mk_layernorm, cls, 1, N, True, LN_ROW_CLASSES.index(cls) + N))
    for M, N, mx in shapes(MAX_ELEMS['layernorm']):
        if M > 1:
            for seed in range(reps(M, N, 5, 3, 2)):
                add((mk_layernorm, 'rowmix', M, N, mx, seed))

    for i, (M, N, mx) in enumerate(shapes(MAX_ELEMS['masked_softmax'])):
        masks = sm_masks(M, N)
        count = reps(M, N, len(masks), 9, 4)
        for j in range(count):
            mask = masks[j % len(masks)]
            # 'const' (bit-exact in every mode) on every third context, the
            # other classes rotating through the rest.
            cls = 'const' if j % 3 == 0 else SM_CLASSES[1 + (i + j) % (len(SM_CLASSES) - 1)]
            add((mk_softmax, cls, M, N, mx, j, mask))

    for cls in MAR_CLASSES:
        for M, N, mx in SMALL:
            for seed in range(24 if cls == 'rawmax' else 6):
                add((mk_max_abs, cls, M, N, mx, seed))
    for i, (M, N, mx) in enumerate(shapes(MAX_ELEMS['max_abs_reduce'])):
        for seed in range(reps(M, N, 3, 2, 2)):
            add((mk_max_abs, MAR_CLASSES[(i + seed) % (len(MAR_CLASSES) - 1)], M, N, mx, seed + 30))

    for kind in ('mar_mar', 'mar_quant', 'mar_quant_deqs', 'seq'):
        for M, N, mx in ((1, 16, True), (16, 64, False), (1, 768, True), (16, 128, False),
                         (5, 64, True), (32, 16, False), (16, 1024, False)):
            for seed in range(reps(M, N, 3, 2, 1)):
                add((mk_chain, kind, M, N, mx, seed))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', required=True)
    parser.add_argument('--ops', help='comma-separated op filter (debug only: the bench '
                                      'rejects a file that does not cover all eight ops)')
    parser.add_argument('--list', action='store_true', help='print one line per case')
    args = parser.parse_args()
    only = set(args.ops.split(',')) if args.ops else None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    counts, total, labels = {}, 0, set()
    tmp = out.with_suffix(out.suffix + '.tmp')
    with tmp.open('wb') as f:
        header = MAGIC + struct.pack('<II', VERSION, 0)
        f.write(header)
        for spec in plan():
            mk, args_ = spec[0], spec[1:]
            case = mk(*args_)
            if only and case.op not in only:
                continue
            if case.label in labels:
                raise RuntimeError(f'duplicate case label {case.label}')
            labels.add(case.label)
            rec = case.finish()
            f.write(rec)
            digest.update(rec)
            counts[case.op] = counts.get(case.op, 0) + 1
            total += 1
            if args.list:
                print(f'{case.label}  timeout={case.timeout} bytes={len(rec)}')
        if total == 0:
            raise RuntimeError('no cases generated')
        f.seek(len(MAGIC) + 4)
        f.write(struct.pack('<I', total))
    tmp.replace(out)
    print(json.dumps({'cases': total, 'per_op': counts, 'bytes': out.stat().st_size,
                      'numpy': np.__version__, 'records_sha256': digest.hexdigest(),
                      'out': str(out)}, sort_keys=True))


if __name__ == '__main__':
    main()
