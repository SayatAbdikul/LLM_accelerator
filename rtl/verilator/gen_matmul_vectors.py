#!/usr/bin/env python3
"""Generated MATMUL shape/data vectors for the chained systolic bench.

Consumed by ``test_systolic_chained.cpp --vectors FILE`` (make target
``test_systolic_vectors``). Output lives in the ignored build/ directory.

Architectural contract exercised (software/docs/isa_spec.md "MATMUL",
rtl/common/src/systolic/systolic_controller.sv):

* CONFIG_TILE M/N/K are zero-based TILE counts; the operands are always whole
  16x16 tiles: M = 16*m, N = 16*n, K = 16*k. There is no sub-tile padding rule
  for MATMUL -- ``m_exact`` (CONFIG_TILE[27:16]) is SFU-only and must be
  ignored. This file stores the one-based tile counts m, n, k.
* src1 = A[M,K] INT8 row-major (16*m*k SRAM rows from src1_off), src2 = B[K,N]
  INT8 row-major (16*k*n rows from src2_off), dst = C[M,N] INT32 little-endian
  row-major (64*m*n rows from dst_off). Offsets are in 16-byte SRAM rows.
* C = A @ B (flags[0]=0, overwrite) or C += A @ B (flags[0]=1, on top of what
  ACCUM already holds). Products and sums are two's-complement INT32 that
  WRAP (no saturation). One MATMUL cannot overflow (K <= 8192 bounds |sum| by
  2**27), so wrap is reachable only through flags=1 over a pre-loaded ACCUM.
* MATMUL writes exactly dst_off + [0, 64*m*n) ACCUM rows and nothing else.
* Gated buffer combinations (every one the RTL executes): src1 and src2 each
  in ABUF or WBUF, dst ACCUM. (ABUF, WBUF) is the only form the compiler
  emits (src1 on the shared Port B, src2 on the dedicated W port); src2 in
  ABUF streams through the systolic Port S; src1 in WBUF is read through the
  shared Port B. With BOTH operands in WBUF only k = 1 is legal: WBUF has one
  read port for the two of them, and with more than one K tile the RTL faults
  when the MATMUL is issued (UNSUPPORTED_OP, fault code 6). An operand in
  ACCUM or a destination outside ACCUM faults the same way; Case.matmul()
  refuses all three, so they cannot end up in a vector file (their fault is
  checked by test_sva_scenarios).
  Legal range in rows: src1_off + 16*m*k and src2_off + 16*k*n each within
  their buffer (8192 rows ABUF, 16384 rows WBUF), dst_off + 64*m*n <= 4096.
  That gives m <= 64, n <= 64, k <= 512, each only in specific corners.
  The operand spans may overlap or coincide when they share a buffer.

Oracle: NumPy int64 matmul reduced modulo 2**32, written here independently of
the golden simulator. Every case is ALSO executed by the golden simulator
(taccel.golden_model) from ISA-encoded instructions and asserted equal, so the
two oracles cannot drift apart silently.

File format (all integers little-endian u32 unless noted):

    "MMULVEC1"  version(=1)  n_cases
    per case : "CASE"  name_len  name[ascii]  n_steps
    per step : kind
       kind 1 LOAD   : buf_id  sram_off  n_rows   payload[n_rows*16 bytes]
       kind 2 MATMUL : m  n  k  m_exact  src1_buf  src1_off  src2_buf  src2_off
                       dst_buf  dst_off  flags
                       expected[(16m)*(16n) int32, row-major] = the dst span
                       right after this MATMUL retires

Steps run in order inside ONE program on one freshly reset machine (LOAD is a
DMA LOAD + SYNC, MATMUL is CONFIG_TILE + MATMUL + SYNC), so several MATMUL
steps in a case are back-to-back MATMULs sharing systolic state. The bench
fills all three SRAMs with junk first; a case therefore has to LOAD every byte
its MATMULs read (asserted here).
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

MAGIC = b'MMULVEC1'
VERSION = 1
CASE_TAG = b'CASE'
STEP_LOAD, STEP_MATMUL = 1, 2
ABUF, WBUF, ACCUM = 0, 1, 2
BUF_NAME = {ABUF: 'ABUF', WBUF: 'WBUF', ACCUM: 'ACCUM'}
ROWS = {ABUF: 8192, WBUF: 16384, ACCUM: 4096}
ROW_BYTES = 16
I32_MIN, I32_MAX = -2**31, 2**31 - 1
SEED = 0x4D4D554C                      # "MMUL"
MAX_FILE_BYTES = 30 * 1024 * 1024
MAX_STEPS = 64
MAX_NAME = 96
DRAM_BYTES = 16 * 1024 * 1024
DRAM_DATA_BASE = 0x10000               # same split the bench uses

PATTERNS = ('uniform', 'all_min', 'all_max', 'max_neg', 'aligned_pos',
            'aligned_neg', 'ext_random', 'ext_checker', 'sparse', 'identity_b',
            'identity_a', 'permutation', 'index_coded', 'row_col_code',
            'one_hot')
STRATA = ('tiny', 'tall', 'wide', 'deep', 'balanced', 'odd')
PRELOADS = ('rand32', 'near_max', 'near_min', 'boundary', 'small')


# --------------------------------------------------------------------------
# Independent oracle
# --------------------------------------------------------------------------
def oracle(a, b, pre=None):
    """INT8 x INT8 -> INT32 with two's-complement wrap.

    Returns (wrapped int32 [M,N], exact int64 [M,N]); ``pre`` is the INT32
    content already in the destination when the accumulate flag is set.
    """
    exact = a.astype(np.int64) @ b.astype(np.int64)
    if pre is not None:
        exact = exact + pre.astype(np.int64)
    wrapped = (exact + 2**31) % 2**32 - 2**31
    return wrapped.astype(np.int32), exact


class Machine:
    """The three SRAMs as bytes, plus which bytes the case itself defined."""

    def __init__(self):
        self.mem = {b: np.zeros(ROWS[b] * ROW_BYTES, np.uint8) for b in ROWS}
        self.defined = {b: np.zeros(ROWS[b] * ROW_BYTES, bool) for b in ROWS}

    def write(self, buf, off_rows, raw):
        lo = off_rows * ROW_BYTES
        hi = lo + len(raw)
        if off_rows < 0 or hi > self.mem[buf].size or len(raw) % ROW_BYTES:
            raise ValueError(f'illegal {BUF_NAME[buf]} write at row {off_rows}')
        self.mem[buf][lo:hi] = np.frombuffer(raw, np.uint8)
        self.defined[buf][lo:hi] = True

    def read(self, buf, off_rows, nbytes, what):
        lo = off_rows * ROW_BYTES
        hi = lo + nbytes
        if off_rows < 0 or hi > self.mem[buf].size:
            raise ValueError(f'{what}: {BUF_NAME[buf]} span out of bounds')
        if not self.defined[buf][lo:hi].all():
            raise ValueError(f'{what}: reads {BUF_NAME[buf]} bytes the case never loaded')
        return self.mem[buf][lo:hi]

    def accum_defined(self, off_rows, words):
        lo = off_rows * ROW_BYTES
        return bool(self.defined[ACCUM][lo:lo + 4 * words].all())


class Case:
    def __init__(self, name):
        if not (0 < len(name) <= MAX_NAME):
            raise ValueError('bad case name')
        self.name = name
        self.steps = []
        self.machine = Machine()
        self.load_bytes = 0

    def load(self, buf, off_rows, array):
        dtype = '<i4' if buf == ACCUM else np.int8
        raw = np.ascontiguousarray(array, dtype=dtype).tobytes()
        if not raw or len(raw) % ROW_BYTES:
            raise ValueError('LOAD payload must be whole 16-byte rows')
        self.machine.write(buf, off_rows, raw)
        self.load_bytes += len(raw)
        self.steps.append({'kind': STEP_LOAD, 'buf': buf, 'off': off_rows, 'raw': raw})

    def matmul(self, m, n, k, *, a_buf=ABUF, a_off=0, b_buf=WBUF, b_off=0, d_off=0,
               acc=False, m_exact=0, pattern='-'):
        M, N, K = 16 * m, 16 * n, 16 * k
        if min(m, n, k) < 1 or not (0 <= m_exact <= 0xFFF):
            raise ValueError('illegal MATMUL fields')
        what = f'{self.name}: MATMUL {m}x{n}x{k}'
        if a_buf not in (ABUF, WBUF) or b_buf not in (ABUF, WBUF):
            raise ValueError(what + ': an operand outside ABUF/WBUF is not a vector case: the '
                             'RTL rejects it with UNSUPPORTED_OP (fault code 6), reserved '
                             'buffer id 3 with BAD_BUF (fault code 5)')
        if a_buf == WBUF and b_buf == WBUF and k != 1:
            raise ValueError(what + ': src1 and src2 both in WBUF with more than one K tile '
                             'is not a vector case: the RTL rejects it with UNSUPPORTED_OP '
                             '(fault code 6); only k = 1 is legal for this buffer pair')
        a = self.machine.read(a_buf, a_off, M * K, what + ' src1').view(np.int8).reshape(M, K)
        b = self.machine.read(b_buf, b_off, K * N, what + ' src2').view(np.int8).reshape(K, N)
        if d_off < 0 or d_off + 64 * m * n > ROWS[ACCUM]:
            raise ValueError(what + ': dst span out of bounds')
        pre = None
        if acc:
            pre = self.machine.read(ACCUM, d_off, 4 * M * N, what + ' accumulate'
                                    ).view('<i4').reshape(M, N)
        expected, exact = oracle(a, b, pre)
        self.machine.write(ACCUM, d_off, expected.astype('<i4').tobytes())
        self.steps.append({
            'kind': STEP_MATMUL, 'm': m, 'n': n, 'k': k, 'm_exact': m_exact,
            'src1_buf': a_buf, 'src1_off': a_off, 'src2_buf': b_buf, 'src2_off': b_off,
            'dst_buf': ACCUM, 'dst_off': d_off, 'flags': int(acc),
            'expected': expected, 'pattern': pattern,
            'wrap_pos': int((exact > I32_MAX).sum()), 'wrap_neg': int((exact < I32_MIN).sum()),
            'exact_max': int((exact == I32_MAX).sum()), 'exact_min': int((exact == I32_MIN).sum()),
            'max_abs': int(np.abs(exact).max()),
            'end_src1': a_off + 16 * m * k == ROWS[a_buf],
            'end_src2': b_off + 16 * k * n == ROWS[b_buf],
            'end_dst': d_off + 64 * m * n == ROWS[ACCUM],
        })
        return expected

    def finish(self):
        if not self.steps or self.steps[-1]['kind'] != STEP_MATMUL:
            raise ValueError(f'{self.name}: a case must end with a MATMUL')
        if len(self.steps) > MAX_STEPS:
            raise ValueError(f'{self.name}: too many steps')
        if DRAM_DATA_BASE + self.load_bytes > DRAM_BYTES:
            raise ValueError(f'{self.name}: LOAD payloads exceed the bench DRAM')
        return self


# --------------------------------------------------------------------------
# Stimulus
# --------------------------------------------------------------------------
def case_rng(name):
    """Per-case legacy MT19937 stream (bit-stream frozen across NumPy releases)."""
    return np.random.RandomState((zlib.crc32(name.encode('ascii')) ^ SEED) & 0xFFFFFFFF)


def ext(sign):
    """+/-1 -> the INT8 extremes +127 / -128."""
    return np.where(np.asarray(sign) < 0, -128, 127).astype(np.int8)


def uniform8(rng, shape):
    return rng.randint(-128, 128, shape).astype(np.int8)


def make_operands(pattern, rng, m, n, k):
    """A[M,K], B[K,N] INT8 for one named data pattern."""
    M, N, K = 16 * m, 16 * n, 16 * k
    i = np.arange(M)[:, None]
    kk_a = np.arange(K)[None, :]
    kk_b = np.arange(K)[:, None]
    j = np.arange(N)[None, :]
    a = np.zeros((M, K), np.int8)
    b = np.zeros((K, N), np.int8)
    if pattern == 'uniform':
        a, b = uniform8(rng, (M, K)), uniform8(rng, (K, N))
    elif pattern == 'all_min':                 # every product +16384
        a[:], b[:] = -128, -128
    elif pattern == 'all_max':                 # every product +16129
        a[:], b[:] = 127, 127
    elif pattern == 'max_neg':                 # every product -16256
        a[:], b[:] = -128, 127
    elif pattern in ('aligned_pos', 'aligned_neg'):
        # Random extreme per k with the signs lined up so that no product
        # cancels: |sum| is maximal for a mixed-sign operand.
        sign = rng.randint(0, 2, K) * 2 - 1
        a[:] = ext(sign)[None, :]
        b[:] = ext(sign if pattern == 'aligned_pos' else -sign)[:, None]
    elif pattern == 'ext_random':
        a = ext(rng.randint(0, 2, (M, K)) * 2 - 1)
        b = ext(rng.randint(0, 2, (K, N)) * 2 - 1)
    elif pattern == 'ext_checker':
        pa, pb = rng.randint(0, 2, 2)
        a = ext(((i + kk_a + pa) & 1) * 2 - 1)
        b = ext(((kk_b * 7 + j + pb) & 1) * 2 - 1)
    elif pattern == 'sparse':
        density = (1 / 64, 1 / 16)[rng.randint(2)]
        a = np.where(rng.random_sample((M, K)) < density, uniform8(rng, (M, K)), 0).astype(np.int8)
        b = np.where(rng.random_sample((K, N)) < density, uniform8(rng, (K, N)), 0).astype(np.int8)
    elif pattern == 'identity_b':              # C[i,j] = sum of A[i,k] with k = j (mod N)
        a = uniform8(rng, (M, K))
        b[np.arange(K), np.arange(K) % N] = 1
    elif pattern == 'identity_a':              # C[i,:] = B[i mod K,:]
        a[np.arange(M), np.arange(M) % K] = 1
        b = uniform8(rng, (K, N))
    elif pattern == 'permutation':             # signed column scatter
        a = uniform8(rng, (M, K))
        b[np.arange(K), rng.permutation(K) % N] = (rng.randint(0, 2, K) * 2 - 1).astype(np.int8)
    elif pattern == 'index_coded':             # every row / column distinct
        a = (((7 * i + 13 * kk_a + 5) % 251) - 125).astype(np.int8)
        b = (((11 * kk_b + 17 * j + 3) % 241) - 120).astype(np.int8)
    elif pattern == 'row_col_code':
        # Rank-1 row-code x column-code on one k lane plus row-tile and
        # column-tile tags on two other lanes: asymmetric in (i, j), so a
        # transposed or mis-indexed result cannot match.
        k0, k1, k2 = 0, K // 2, K - 1
        a[:, k0] = (np.arange(M) * 37 + 11) % 127 + 1
        b[k0, :] = -((np.arange(N) * 29 + 5) % 127 + 1)
        a[:, k1] = (np.arange(M) // 16) % 127 + 1
        b[k1, :] = 1
        a[:, k2] = 1
        b[k2, :] = -((np.arange(N) // 16) % 127 + 1)
    elif pattern == 'one_hot':
        # A handful of single non-zero operand pairs at tile corners/edges.
        def pick(size):
            options = [0, 15, size - 16, size - 1, int(rng.randint(size))]
            return options[rng.randint(len(options))]
        for _ in range(3):
            i0, j0, k0 = pick(M), pick(N), pick(K)
            a[i0, k0] = (-128, 127, -1, 1, 77)[rng.randint(5)]
            b[k0, j0] = (-128, 127, -1, 1, -53)[rng.randint(5)]
    else:
        raise ValueError(pattern)
    return a, b


def make_preload(kind, rng, product):
    """INT32 ACCUM content to accumulate on top of; ``product`` is exact A@B."""
    shape = product.shape
    if kind == 'rand32':
        pre = rng.randint(I32_MIN, I32_MAX + 1, shape, dtype=np.int64)
    elif kind == 'near_max':
        pre = I32_MAX - rng.randint(0, 1 << 20, shape, dtype=np.int64)
    elif kind == 'near_min':
        pre = I32_MIN + rng.randint(0, 1 << 20, shape, dtype=np.int64)
    elif kind == 'small':
        pre = rng.randint(-1000, 1001, shape, dtype=np.int64)
    elif kind == 'boundary':
        # Per element either land exactly on the INT32 limit (no wrap) or step
        # one past it (wrap to the opposite limit), on the side the product
        # pushes towards.
        step = rng.randint(0, 2, shape, dtype=np.int64)
        up = I32_MAX - product + step          # product > 0: MAX exactly / MAX+1
        down = I32_MIN - product - step        # product < 0: MIN exactly / MIN-1
        flat = np.where(step == 1, I32_MAX, I32_MIN)
        pre = np.where(product > 0, up, np.where(product < 0, down, flat))
    else:
        raise ValueError(kind)
    if pre.min() < I32_MIN or pre.max() > I32_MAX:
        raise ValueError('preload outside INT32')
    return pre.astype(np.int32)


def legal(m, n, k, b_buf=WBUF):
    if min(m, n, k) < 1 or m * n * 64 > ROWS[ACCUM]:
        return False
    if b_buf == WBUF:
        return 16 * m * k <= ROWS[ABUF] and 16 * k * n <= ROWS[WBUF]
    return 16 * k * (m + n) <= ROWS[ABUF]


def shape_bytes(m, n, k):
    return 256 * m * k + 256 * k * n + 1024 * m * n


def sample_shape(rng, stratum, b_buf=WBUF, max_bytes=72 * 1024):
    for _ in range(100000):
        if stratum == 'tiny':
            m, n, k = (int(v) for v in rng.randint(1, 4, 3))
        elif stratum == 'tall':
            m = int(rng.randint(5, 65))
            n = int(rng.randint(1, min(3, 64 // m) + 1))
            k = int(rng.randint(1, 9))
        elif stratum == 'wide':
            n = int(rng.randint(5, 65))
            m = int(rng.randint(1, min(3, 64 // n) + 1))
            k = int(rng.randint(1, 9))
        elif stratum == 'deep':
            m, n = (int(v) for v in rng.randint(1, 3, 2))
            k = int(rng.randint(17, 129))
        elif stratum == 'balanced':
            m, n = (int(v) for v in rng.randint(2, 9, 2))
            k = int(rng.randint(2, 17))
        elif stratum == 'odd':                 # no power-of-two tile counts
            m, n, k = (int(v) for v in rng.choice([3, 5, 7, 9, 11, 13], 3))
        else:
            raise ValueError(stratum)
        if legal(m, n, k, b_buf) and shape_bytes(m, n, k) <= max_bytes:
            return m, n, k
    raise RuntimeError(f'no legal {stratum} shape')


def place(rng, m, n, k, b_buf, mode):
    """(src1_off, src2_off, dst_off) in rows: all zero, random, or end-aligned."""
    ra, rb, rd = 16 * m * k, 16 * k * n, 64 * m * n
    if b_buf == WBUF:
        if mode == 'zero':
            return 0, 0, 0
        if mode == 'end':
            return ROWS[ABUF] - ra, ROWS[WBUF] - rb, ROWS[ACCUM] - rd
        return (int(rng.randint(0, ROWS[ABUF] - ra + 1)),
                int(rng.randint(0, ROWS[WBUF] - rb + 1)),
                int(rng.randint(0, ROWS[ACCUM] - rd + 1)))
    # src2 shares ABUF with src1: disjoint spans in either order.
    free = ROWS[ABUF] - ra - rb
    if mode == 'zero':
        return 0, ra, 0
    g1 = int(rng.randint(0, free + 1))
    g2 = free - g1 if mode == 'end' else int(rng.randint(0, free - g1 + 1))
    d_off = ROWS[ACCUM] - rd if mode == 'end' else int(rng.randint(0, ROWS[ACCUM] - rd + 1))
    if rng.randint(2):
        return g1, g1 + ra + g2, d_off
    return g1 + rb + g2, g1, d_off


def single(name, m, n, k, pattern, *, b_buf=WBUF, mode='zero', preload=None, m_exact=0):
    """One LOAD-A, LOAD-B, [LOAD-ACCUM], MATMUL program."""
    rng = case_rng(name)
    case = Case(name)
    a, b = make_operands(pattern, rng, m, n, k)
    a_off, b_off, d_off = place(rng, m, n, k, b_buf, mode)
    case.load(ABUF, a_off, a)
    case.load(b_buf, b_off, b)
    if preload is not None:
        case.load(ACCUM, d_off, make_preload(preload, rng, oracle(a, b)[1]))
    case.matmul(m, n, k, a_off=a_off, b_buf=b_buf, b_off=b_off, d_off=d_off,
                acc=preload is not None, m_exact=m_exact, pattern=pattern)
    return case.finish()


def corner_cases():
    """The smallest and largest shapes the SRAM sizes permit, and friends."""
    out = [
        single('corner_min_1x1x1', 1, 1, 1, 'uniform'),
        single('corner_min_1x1x1_end_offsets', 1, 1, 1, 'index_coded', mode='end'),
        # k = 512: A fills ABUF. All -128 gives the largest single-MATMUL sum, 2**27.
        single('corner_kmax_1x1x512_all_min', 1, 1, 512, 'all_min'),
        single('corner_kmax_1x1x512_boundary', 1, 1, 512, 'uniform', preload='boundary'),
        # k*n = 1024: A fills ABUF and B fills WBUF completely.
        single('corner_full_abuf_wbuf_1x2x512', 1, 2, 512, 'uniform'),
        single('corner_kmax_2x1x256_max_neg_near_min', 2, 1, 256, 'max_neg', preload='near_min'),
        # m = 64 (ACCUM full, and ABUF full at k = 8).
        single('corner_mmax_64x1x8', 64, 1, 8, 'index_coded'),
        single('corner_mmax_64x1x1_max_neg', 64, 1, 1, 'max_neg'),
        # n = 64 (ACCUM full, and WBUF full at k = 16).
        single('corner_nmax_1x64x16', 1, 64, 16, 'uniform'),
        single('corner_nmax_1x64x1_row_col_code', 1, 64, 1, 'row_col_code'),
        # Largest work: 64 output tiles x 64 K tiles (ABUF and ACCUM full).
        single('corner_volume_8x8x64', 8, 8, 64, 'uniform'),
        single('corner_volume_8x8x64_aligned_near_max', 8, 8, 64, 'aligned_pos',
               preload='near_max'),
        single('corner_4x16x32_ext_random', 4, 16, 32, 'ext_random'),
        single('corner_16x4x32_sparse', 16, 4, 32, 'sparse'),
        # Non-power-of-two tile counts next to every limit at once.
        single('corner_5x12x85', 5, 12, 85, 'uniform', mode='end'),
        # src2 in ABUF: A and B together fill ABUF.
        single('corner_abuf_src2_1x1x256', 1, 1, 256, 'uniform', b_buf=ABUF, mode='end'),
        single('corner_abuf_src2_4x4x64', 4, 4, 64, 'index_coded', b_buf=ABUF, mode='end'),
    ]
    # src1 and src2 are the very same ABUF rows (m == n so both spans coincide).
    name = 'corner_abuf_alias_2x2x3'
    rng = case_rng(name)
    case = Case(name)
    case.load(ABUF, 100, uniform8(rng, (32 * 48,)))
    case.matmul(2, 2, 3, a_off=100, b_buf=ABUF, b_off=100, d_off=7, pattern='uniform')
    out.append(case.finish())
    return out


def grid_cases():
    """Every data pattern in every shape stratum, twice.

    Seed 0 overwrites (flags=0); seed 1 accumulates on a pre-loaded ACCUM with
    the preload kinds rotating. Offsets, the src2 buffer and m_exact rotate on
    co-prime periods so they decorrelate from pattern and stratum.
    """
    out = []
    idx = 0
    for seed in range(2):
        for stratum in STRATA:
            for pattern in PATTERNS:
                name = f'grid_{stratum}_{pattern}_s{seed}'
                rng = case_rng(name + '/shape')
                b_buf = ABUF if idx % 6 == 5 else WBUF
                m, n, k = sample_shape(rng, stratum, b_buf)
                mode = ('zero', 'random', 'random', 'end', 'random')[idx % 5]
                preload = PRELOADS[idx % len(PRELOADS)] if seed else None
                m_exact = int(rng.randint(1, 4096)) if idx % 7 == 3 else 0
                out.append(single(name, m, n, k, pattern, b_buf=b_buf, mode=mode,
                                  preload=preload, m_exact=m_exact))
                idx += 1
    return out


def random_cases(count):
    out = []
    for idx in range(count):
        name = f'random_{idx:03d}'
        rng = case_rng(name + '/shape')
        b_buf = ABUF if rng.randint(5) == 0 else WBUF
        m, n, k = sample_shape(rng, STRATA[rng.randint(len(STRATA))], b_buf)
        pattern = PATTERNS[rng.randint(len(PATTERNS))]
        mode = ('zero', 'random', 'end')[rng.randint(3)]
        preload = PRELOADS[rng.randint(len(PRELOADS))] if rng.randint(3) == 0 else None
        out.append(single(name, m, n, k, pattern, b_buf=b_buf, mode=mode, preload=preload))
    return out


def load_ab(case, rng, m, n, k, pattern, a_off, b_off, b_buf=WBUF):
    a, b = make_operands(pattern, rng, m, n, k)
    case.load(ABUF, a_off, a)
    case.load(b_buf, b_off, b)
    return a, b


def sequence_cases():
    """Several MATMULs in one program: stale-state exposure."""
    out = []

    # Different shapes back to back, each into its own ACCUM span.
    for idx in range(10):
        name = f'seq_shapes_{idx}'
        rng = case_rng(name)
        case = Case(name)
        d_next = 0
        for _ in range(int(rng.randint(3, 6))):
            m, n, k = sample_shape(rng, STRATA[rng.randint(len(STRATA))], max_bytes=20 * 1024)
            pattern = PATTERNS[rng.randint(len(PATTERNS))]
            a_off, b_off, _ = place(rng, m, n, k, WBUF, 'random')
            load_ab(case, rng, m, n, k, pattern, a_off, b_off)
            d_off = d_next if d_next + 64 * m * n <= ROWS[ACCUM] else 0
            d_next = d_off + 64 * m * n
            case.matmul(m, n, k, a_off=a_off, b_off=b_off, d_off=d_off, pattern=pattern)
        out.append(case.finish())

    # K-tile count 1 -> many -> 1 on the same destination (K-loop state).
    for idx in range(6):
        name = f'seq_k_1_many_1_{idx}'
        rng = case_rng(name)
        case = Case(name)
        for k in (1, int(rng.randint(20, 97)), 1, int(rng.randint(2, 6))):
            m, n = (int(v) for v in rng.randint(1, 4, 2))
            pattern = ('uniform', 'ext_random', 'index_coded')[rng.randint(3)]
            a_off, b_off, _ = place(rng, m, n, k, WBUF, 'random')
            load_ab(case, rng, m, n, k, pattern, a_off, b_off)
            case.matmul(m, n, k, a_off=a_off, b_off=b_off, d_off=0, pattern=pattern)
        out.append(case.finish())

    # Large -> 1x1 -> large output grid on the same destination (M/N-loop and
    # drain-address state); the small result must leave the old tail intact.
    for idx in range(6):
        name = f'seq_shrink_grow_{idx}'
        rng = case_rng(name)
        case = Case(name)
        big1 = sample_shape(rng, ('tall', 'wide', 'balanced')[idx % 3], max_bytes=40 * 1024)
        big2 = sample_shape(rng, ('wide', 'balanced', 'tall')[idx % 3], max_bytes=40 * 1024)
        for m, n, k in (big1, (1, 1, 1), big2, (1, 1, int(rng.randint(1, 4)))):
            load_ab(case, rng, m, n, k, 'uniform', 0, 0)
            case.matmul(m, n, k, pattern='uniform')
        out.append(case.finish())

    # K-split accumulate chain exactly as the compiler tiles a wide K: strip 0
    # overwrites, later strips accumulate; the total must be the full product.
    for idx in range(10):
        name = f'seq_ksplit_{idx}'
        rng = case_rng(name)
        case = Case(name)
        m, n = (int(v) for v in rng.randint(1, 5, 2))
        strips = [int(v) for v in rng.randint(1, 7, int(rng.randint(2, 6)))]
        pattern = ('uniform', 'ext_random', 'aligned_pos', 'sparse', 'index_coded')[idx % 5]
        a_full, b_full = make_operands(pattern, rng, m, n, sum(strips))
        d_off = int(rng.randint(0, ROWS[ACCUM] - 64 * m * n + 1))
        a_off = b_off = k_done = 0
        for s, k in enumerate(strips):
            cols = slice(16 * k_done, 16 * (k_done + k))
            case.load(ABUF, a_off, a_full[:, cols])
            case.load(WBUF, b_off, b_full[cols, :])
            case.matmul(m, n, k, a_off=a_off, b_off=b_off, d_off=d_off, acc=s > 0, pattern=pattern)
            k_done += k
            if idx % 2:                        # odd cases: fresh operand rows per strip
                a_off += 16 * m * k
                b_off += 16 * k * n
        want = oracle(a_full, b_full)[0]
        have = case.machine.read(ACCUM, d_off, 4 * want.size, name).view('<i4').reshape(want.shape)
        if not np.array_equal(have, want):
            raise AssertionError(f'{name}: K-split chain is not the full product')
        out.append(case.finish())

    # Accumulate with a different M x N interpretation of an already written
    # span (partial overlap of earlier results).
    for idx in range(8):
        name = f'seq_acc_overlap_{idx}'
        rng = case_rng(name)
        case = Case(name)
        m0, n0 = (int(v) for v in rng.randint(2, 6, 2))
        k0 = int(rng.randint(1, 5))
        d0 = int(rng.randint(0, ROWS[ACCUM] - 64 * m0 * n0 + 1))
        load_ab(case, rng, m0, n0, k0, 'uniform', 0, 0)
        case.matmul(m0, n0, k0, d_off=d0, pattern='uniform')
        for _ in range(int(rng.randint(2, 5))):
            while True:
                m, n = (int(v) for v in rng.randint(1, 6, 2))
                if m * n <= m0 * n0:
                    break
            k = int(rng.randint(1, 5))
            d_off = d0 + int(rng.randint(0, 64 * (m0 * n0 - m * n) + 1))
            pattern = ('uniform', 'ext_random', 'max_neg', 'all_min')[rng.randint(4)]
            load_ab(case, rng, m, n, k, pattern, 0, 0)
            case.matmul(m, n, k, d_off=d_off, acc=True, pattern=pattern)
        out.append(case.finish())

    # Operands loaded once, then re-read with different shapes and offsets.
    for idx in range(6):
        name = f'seq_reuse_operands_{idx}'
        rng = case_rng(name)
        case = Case(name)
        rows_a, rows_b = 16 * int(rng.randint(12, 33)), 16 * int(rng.randint(12, 33))
        base_a = int(rng.randint(0, ROWS[ABUF] - rows_a + 1))
        base_b = int(rng.randint(0, ROWS[WBUF] - rows_b + 1))
        case.load(ABUF, base_a, uniform8(rng, (rows_a * 16,)))
        case.load(WBUF, base_b, uniform8(rng, (rows_b * 16,)))
        d_next = 0
        for _ in range(int(rng.randint(3, 6))):
            while True:
                m, n, k = (int(v) for v in rng.randint(1, 7, 3))
                if 16 * m * k <= rows_a and 16 * k * n <= rows_b:
                    break
            a_off = base_a + int(rng.randint(0, rows_a - 16 * m * k + 1))
            b_off = base_b + int(rng.randint(0, rows_b - 16 * k * n + 1))
            case.matmul(m, n, k, a_off=a_off, b_off=b_off, d_off=d_next, pattern='uniform')
            d_next += 64 * m * n
        out.append(case.finish())

    # Long programs of small MATMULs, accumulate wherever ACCUM is defined.
    for idx in range(4):
        name = f'seq_long_{idx}'
        rng = case_rng(name)
        case = Case(name)
        for _ in range(int(rng.randint(12, 17))):
            m, n, k = sample_shape(rng, ('tiny', 'tiny', 'balanced', 'odd')[rng.randint(4)],
                                   max_bytes=24 * 1024)
            pattern = PATTERNS[rng.randint(len(PATTERNS))]
            b_buf = ABUF if rng.randint(4) == 0 and legal(m, n, k, ABUF) else WBUF
            a_off, b_off, _ = place(rng, m, n, k, b_buf, 'random')
            d_off = (0, 0, 64, 448)[rng.randint(4)]
            acc = bool(rng.randint(2)) and case.machine.accum_defined(d_off, 256 * m * n)
            load_ab(case, rng, m, n, k, pattern, a_off, b_off, b_buf)
            case.matmul(m, n, k, a_off=a_off, b_buf=b_buf, b_off=b_off, d_off=d_off,
                        acc=acc, pattern=pattern)
        out.append(case.finish())

    # The same accumulating MATMUL repeated: several wraps of one element.
    for idx in range(4):
        name = f'seq_acc_repeat_{idx}'
        rng = case_rng(name)
        case = Case(name)
        m, n, k = ((1, 1, 64), (2, 3, 16), (3, 1, 32), (1, 4, 100))[idx]
        pattern = ('all_min', 'max_neg', 'aligned_pos', 'aligned_neg')[idx]
        a, b = load_ab(case, rng, m, n, k, pattern, 0, 0)
        case.load(ACCUM, 0, make_preload(('near_max', 'near_min')[idx % 2], rng, oracle(a, b)[1]))
        for _ in range(int(rng.randint(3, 7))):
            case.matmul(m, n, k, acc=True, pattern=pattern)
        out.append(case.finish())

    return out


def place_wbuf_src1(rng, m, n, k, b_buf, mode):
    """(src1_off, src2_off, dst_off) in rows for src1 in WBUF."""
    ra, rb, rd = 16 * m * k, 16 * k * n, 64 * m * n
    d_off = {'zero': 0, 'end': ROWS[ACCUM] - rd}.get(mode)
    if d_off is None:
        d_off = int(rng.randint(0, ROWS[ACCUM] - rd + 1))
    if b_buf == ABUF:
        if mode == 'zero':
            return 0, 0, d_off
        if mode == 'end':
            return ROWS[WBUF] - ra, ROWS[ABUF] - rb, d_off
        return (int(rng.randint(0, ROWS[WBUF] - ra + 1)),
                int(rng.randint(0, ROWS[ABUF] - rb + 1)), d_off)
    # Both operands in WBUF (k = 1): disjoint spans in either order.
    free = ROWS[WBUF] - ra - rb
    if mode == 'zero':
        return 0, ra, d_off
    g1 = int(rng.randint(0, free + 1))
    g2 = free - g1 if mode == 'end' else int(rng.randint(0, free - g1 + 1))
    if rng.randint(2):
        return g1, g1 + ra + g2, d_off
    return g1 + rb + g2, g1, d_off


def single_wbuf_src1(name, m, n, k, pattern, *, b_buf=ABUF, mode='zero', preload=None):
    """One LOAD-A (into WBUF), LOAD-B, [LOAD-ACCUM], MATMUL program."""
    rng = case_rng(name)
    case = Case(name)
    a, b = make_operands(pattern, rng, m, n, k)
    a_off, b_off, d_off = place_wbuf_src1(rng, m, n, k, b_buf, mode)
    case.load(WBUF, a_off, a)
    case.load(b_buf, b_off, b)
    if preload is not None:
        case.load(ACCUM, d_off, make_preload(preload, rng, oracle(a, b)[1]))
    case.matmul(m, n, k, a_buf=WBUF, a_off=a_off, b_buf=b_buf, b_off=b_off, d_off=d_off,
                acc=preload is not None, pattern=pattern)
    return case.finish()


def operand_placement_cases():
    """src1 in WBUF: with src2 in ABUF (any k) and with src2 in WBUF (k = 1).

    The compiler never emits either, but the RTL executes both, so they are
    gated like the rest: extremes of the row ranges, every data pattern in
    both flag values, operand spans that coincide or overlap (also for two
    operands in ABUF), and programs that switch between all four operand
    placements.
    """
    out = [
        # src2 in ABUF. k = 512 with m = 2 fills WBUF (src1) AND ABUF (src2).
        single_wbuf_src1('wsrc1_min_1x1x1', 1, 1, 1, 'uniform'),
        single_wbuf_src1('wsrc1_min_1x1x1_end_offsets', 1, 1, 1, 'index_coded', mode='end'),
        single_wbuf_src1('wsrc1_full_wbuf_abuf_2x1x512', 2, 1, 512, 'uniform'),
        single_wbuf_src1('wsrc1_kmax_1x1x512_boundary', 1, 1, 512, 'ext_random',
                         preload='boundary', mode='end'),
        single_wbuf_src1('wsrc1_mmax_64x1x16', 64, 1, 16, 'index_coded'),       # WBUF, ACCUM full
        single_wbuf_src1('wsrc1_nmax_1x64x8', 1, 64, 8, 'row_col_code'),        # ABUF, ACCUM full
        single_wbuf_src1('wsrc1_volume_8x8x64', 8, 8, 64, 'uniform', mode='end'),
        single_wbuf_src1('wsrc1_5x12x42_near_min', 5, 12, 42, 'max_neg', preload='near_min',
                         mode='end'),
        # Both operands in WBUF: only k = 1 exists.
        single_wbuf_src1('wsrc12_min_1x1x1', 1, 1, 1, 'uniform', b_buf=WBUF),
        single_wbuf_src1('wsrc12_min_1x1x1_end_offsets', 1, 1, 1, 'index_coded', b_buf=WBUF,
                         mode='end'),
        single_wbuf_src1('wsrc12_mmax_64x1x1', 64, 1, 1, 'row_col_code', b_buf=WBUF, mode='end'),
        single_wbuf_src1('wsrc12_nmax_1x64x1', 1, 64, 1, 'uniform', b_buf=WBUF),
        single_wbuf_src1('wsrc12_volume_8x8x1_near_max', 8, 8, 1, 'aligned_pos', b_buf=WBUF,
                         preload='near_max', mode='end'),
        single_wbuf_src1('wsrc12_7x9x1', 7, 9, 1, 'ext_checker', b_buf=WBUF, mode='random'),
    ]

    # src1 and src2 are the very same rows of one buffer (m == n), or share
    # some of them: in WBUF with the one K tile that is legal there, in ABUF
    # with several (the original cases never let two ABUF operands overlap).
    for name, buf, m, n, k, a_off, b_off in (
            ('wsrc12_alias_3x3x1', WBUF, 3, 3, 1, 500, 500),
            ('wsrc12_overlap_4x2x1', WBUF, 4, 2, 1, 16320, 16352),
            ('wsrc12_overlap_2x5x1', WBUF, 2, 5, 1, 31, 0),
            ('asrc12_alias_3x3x4', ABUF, 3, 3, 4, 700, 700),
            ('asrc12_overlap_2x4x3', ABUF, 2, 4, 3, 8000, 8000),
            ('asrc12_overlap_5x2x2', ABUF, 5, 2, 2, 40, 0)):
        rng = case_rng(name)
        case = Case(name)
        lo = min(a_off, b_off)
        hi = max(a_off + 16 * m * k, b_off + 16 * k * n)
        case.load(buf, lo, uniform8(rng, ((hi - lo) * 16,)))
        case.load(ACCUM, 9, uniform8(rng, (1024 * m * n,)).view('<i4'))
        case.matmul(m, n, k, a_buf=buf, a_off=a_off, b_buf=buf, b_off=b_off, d_off=9,
                    acc=True, pattern='uniform')
        out.append(case.finish())

    # Every data pattern for both placements; flags, offsets and preload kinds
    # rotate on co-prime periods.
    idx = 0
    for b_buf, tag in ((ABUF, 'wsrc1'), (WBUF, 'wsrc12')):
        for pattern in PATTERNS:
            for seed in range(2):
                name = f'{tag}_grid_{pattern}_s{seed}'
                rng = case_rng(name + '/shape')
                stratum = STRATA[idx % len(STRATA)]
                while True:
                    m, n, k = sample_shape(rng, stratum, max_bytes=40 * 1024)
                    if b_buf == WBUF:
                        k = 1
                    if 16 * k * n <= ROWS[b_buf] and (b_buf == ABUF or 16 * (m + n) <= ROWS[WBUF]):
                        break
                mode = ('zero', 'random', 'end', 'random', 'random')[idx % 5]
                preload = PRELOADS[idx % len(PRELOADS)] if seed else None
                out.append(single_wbuf_src1(name, m, n, k, pattern, b_buf=b_buf, mode=mode,
                                            preload=preload))
                idx += 1

    # One program that walks all four operand placements back to back on the
    # same operand bytes (loaded into both buffers), accumulating on one
    # destination: the systolic state left by one placement meets the next.
    for idx in range(6):
        name = f'wsrc_seq_mixed_{idx}'
        rng = case_rng(name)
        case = Case(name)
        m, n = (int(v) for v in rng.randint(1, 5, 2))
        k_big = int(rng.randint(2, 9))
        d_off = int(rng.randint(0, ROWS[ACCUM] - 64 * m * n + 1))
        a_rows, b_rows = 16 * m * k_big, 16 * k_big * n
        a_raw = uniform8(rng, (a_rows * 16,))
        b_raw = uniform8(rng, (b_rows * 16,))
        base = {(ABUF, 'a'): 0, (ABUF, 'b'): a_rows, (WBUF, 'a'): 64, (WBUF, 'b'): 64 + a_rows}
        for buf in (ABUF, WBUF):
            case.load(buf, base[buf, 'a'], a_raw)
            case.load(buf, base[buf, 'b'], b_raw)
        order = [(ABUF, WBUF), (WBUF, ABUF), (WBUF, WBUF), (ABUF, ABUF), (WBUF, ABUF), (WBUF, WBUF)]
        order = [order[i] for i in rng.permutation(len(order))]
        for step, (a_buf, b_buf) in enumerate(order):
            if (a_buf, b_buf) == (WBUF, WBUF):
                k = 1
            elif step % 2:
                k = k_big
            else:
                k = int(rng.randint(1, k_big + 1))
            case.matmul(m, n, k, a_buf=a_buf, a_off=base[a_buf, 'a'], b_buf=b_buf,
                        b_off=base[b_buf, 'b'], d_off=d_off, acc=step > 0, pattern='uniform')
        out.append(case.finish())

    # K-split accumulate chain with src1 in WBUF and src2 in ABUF.
    for idx in range(4):
        name = f'wsrc1_seq_ksplit_{idx}'
        rng = case_rng(name)
        case = Case(name)
        m, n = (int(v) for v in rng.randint(1, 5, 2))
        strips = [int(v) for v in rng.randint(1, 7, int(rng.randint(2, 5)))]
        pattern = ('uniform', 'ext_random', 'aligned_neg', 'index_coded')[idx]
        a_full, b_full = make_operands(pattern, rng, m, n, sum(strips))
        d_off = int(rng.randint(0, ROWS[ACCUM] - 64 * m * n + 1))
        a_off = b_off = k_done = 0
        for s, k in enumerate(strips):
            cols = slice(16 * k_done, 16 * (k_done + k))
            case.load(WBUF, a_off, a_full[:, cols])
            case.load(ABUF, b_off, b_full[cols, :])
            case.matmul(m, n, k, a_buf=WBUF, a_off=a_off, b_buf=ABUF, b_off=b_off, d_off=d_off,
                        acc=s > 0, pattern=pattern)
            k_done += k
            a_off += 16 * m * k
            b_off += 16 * k * n
        want = oracle(a_full, b_full)[0]
        have = case.machine.read(ACCUM, d_off, 4 * want.size, name).view('<i4').reshape(want.shape)
        if not np.array_equal(have, want):
            raise AssertionError(f'{name}: K-split chain is not the full product')
        out.append(case.finish())
    return out


def cases():
    """All cases, in file order.

    How the count (392 cases / 623 MATMULs) was chosen: the grid is the full
    cross of 15 data patterns x 6 shape strata x 2 seeds (180; seed 1 is the
    accumulate half), so every pattern meets every stratum in both flag
    values. On top of that come the 18 hand-placed corners that hold the
    dimension and offset extremes, 54 multi-MATMUL programs and 50 draws with
    every choice (stratum, pattern, buffers, offsets, preload) random. Those
    302 cases keep src1 in ABUF; operand_placement_cases() adds the two
    placements with src1 in WBUF and operands that share rows (90 cases,
    127 MATMULs). The floors asserted in coverage() hold with margin, and the
    whole set costs about 5.1 M simulated cycles (roughly 45 s of Verilator on
    one idle core) and 22 MB, inside the 2 minute / 30 MB budget.
    """
    out = corner_cases() + grid_cases() + sequence_cases() + random_cases(50)
    # Appended last: every case above keeps its position and its bytes.
    out += operand_placement_cases()
    names = [case.name for case in out]
    if len(set(names)) != len(names):
        raise AssertionError('duplicate case names')
    return out


# --------------------------------------------------------------------------
# Cross-check against the golden simulator
# --------------------------------------------------------------------------
def golden_check(vectors):
    """Run every case through the golden model and compare with the oracle."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'software'))
    from taccel.golden_model.simulator import Simulator
    from taccel.golden_model.state import MachineState
    from taccel.isa import (ConfigTileInsn, HaltInsn, LoadInsn, MatmulInsn,
                            SetAddrHiInsn, SetAddrLoInsn, SyncInsn, decode, encode)

    state = MachineState()
    sim = Simulator(state)

    def execute(insn):                         # through the ISA encoding, like DRAM
        sim._execute(decode(encode(insn)))

    checked = 0
    for case in vectors:
        state.reset()
        addr = DRAM_DATA_BASE
        for index, step in enumerate(case.steps):
            if step['kind'] == STEP_LOAD:
                raw = step['raw']
                state.dram[addr:addr + len(raw)] = raw
                execute(SetAddrLoInsn(addr_reg=0, imm28=addr & 0xFFFFFFF))
                execute(SetAddrHiInsn(addr_reg=0, imm28=addr >> 28))
                execute(LoadInsn(buf_id=step['buf'], sram_off=step['off'],
                                 xfer_len=len(raw) // ROW_BYTES, addr_reg=0, dram_off=0))
                execute(SyncInsn(resource_mask=0b001))
                addr += len(raw)
                continue
            execute(ConfigTileInsn(M=step['m'] - 1, N=step['n'] - 1, K=step['k'] - 1,
                                   m_exact=step['m_exact']))
            execute(MatmulInsn(src1_buf=step['src1_buf'], src1_off=step['src1_off'],
                               src2_buf=step['src2_buf'], src2_off=step['src2_off'],
                               dst_buf=step['dst_buf'], dst_off=step['dst_off'],
                               flags=step['flags']))
            execute(SyncInsn(resource_mask=0b010))
            want = step['expected']
            lo = step['dst_off'] * 4
            got = state.accum[lo:lo + want.size].reshape(want.shape)
            if not np.array_equal(got, want):
                bad = np.argwhere(got != want)[0]
                raise AssertionError(
                    f'{case.name} step {index}: golden simulator disagrees with the NumPy '
                    f'oracle at {tuple(int(v) for v in bad)}: golden={got[tuple(bad)]} '
                    f'oracle={want[tuple(bad)]}')
            checked += 1
        execute(HaltInsn())
        if not state.halted:
            raise AssertionError(f'{case.name}: golden simulator did not halt')
        # Whole ACCUM: what the case defined matches, and the golden model
        # wrote nothing outside the spans the oracle accounts for.
        mine = case.machine.mem[ACCUM].view('<i4')
        mask = case.machine.defined[ACCUM].reshape(-1, 4).all(axis=1)
        if not np.array_equal(state.accum[mask], mine[mask]) or state.accum[~mask].any():
            raise AssertionError(f'{case.name}: golden ACCUM image disagrees with the oracle')
    return checked


# --------------------------------------------------------------------------
# Coverage accounting and file output
# --------------------------------------------------------------------------
def coverage(vectors):
    steps = [s for case in vectors for s in case.steps if s['kind'] == STEP_MATMUL]
    per_case = [sum(s['kind'] == STEP_MATMUL for s in case.steps) for case in vectors]
    cov = {
        'cases': len(vectors),
        'matmuls': len(steps),
        'm_tiles': [min(s['m'] for s in steps), max(s['m'] for s in steps)],
        'n_tiles': [min(s['n'] for s in steps), max(s['n'] for s in steps)],
        'k_tiles': [min(s['k'] for s in steps), max(s['k'] for s in steps)],
        'distinct_m': len({s['m'] for s in steps}),
        'distinct_n': len({s['n'] for s in steps}),
        'distinct_k': len({s['k'] for s in steps}),
        'distinct_shapes': len({(s['m'], s['n'], s['k']) for s in steps}),
        'm_ne_n': sum(s['m'] != s['n'] for s in steps),
        'all_dims_differ': sum(len({s['m'], s['n'], s['k']}) == 3 for s in steps),
        'accumulate': sum(s['flags'] for s in steps),
        'src2_abuf': sum(s['src2_buf'] == ABUF for s in steps),
        'src1_wbuf_src2_abuf': sum((s['src1_buf'], s['src2_buf']) == (WBUF, ABUF) for s in steps),
        'src1_wbuf_src2_wbuf': sum((s['src1_buf'], s['src2_buf']) == (WBUF, WBUF) for s in steps),
        'm_exact_nonzero': sum(s['m_exact'] != 0 for s in steps),
        'offset_nonzero': {key: sum(s[key] != 0 for s in steps)
                           for key in ('src1_off', 'src2_off', 'dst_off')},
        'end_aligned': {key: sum(bool(s[key]) for s in steps)
                        for key in ('end_src1', 'end_src2', 'end_dst')},
        'multi_matmul_cases': sum(c > 1 for c in per_case),
        'max_matmuls_in_case': max(per_case),
        'patterns': {p: sum(s['pattern'] == p for s in steps) for p in PATTERNS},
        'result_elements': sum(s['expected'].size for s in steps),
        'wrap_pos_elements': sum(s['wrap_pos'] for s in steps),
        'wrap_neg_elements': sum(s['wrap_neg'] for s in steps),
        'exact_int32_max_elements': sum(s['exact_max'] for s in steps),
        'exact_int32_min_elements': sum(s['exact_min'] for s in steps),
        'max_abs_single_matmul': max(s['max_abs'] for s in steps if not s['flags']),
    }
    # The gate is only worth its name if these hold; fail generation otherwise.
    assert cov['m_tiles'] == [1, 64] and cov['n_tiles'] == [1, 64], cov
    assert cov['k_tiles'] == [1, 512], cov
    for dim in 'mnk':
        assert {s[dim] for s in steps} >= set(range(1, 9)), dim
    assert cov['cases'] >= 200 and cov['distinct_shapes'] >= 150
    assert cov['m_ne_n'] * 2 > cov['matmuls']
    assert cov['accumulate'] >= 100 and cov['src2_abuf'] >= 20 and cov['m_exact_nonzero'] >= 10
    assert cov['src1_wbuf_src2_abuf'] >= 40 and cov['src1_wbuf_src2_wbuf'] >= 40, cov
    for pair in ((WBUF, ABUF), (WBUF, WBUF)):
        mine = [s for s in steps if (s['src1_buf'], s['src2_buf']) == pair]
        assert {s['flags'] for s in mine} == {0, 1}, pair
        assert {s['pattern'] for s in mine} >= set(PATTERNS), pair
        assert max(s['m'] for s in mine) == 64 and max(s['n'] for s in mine) == 64, pair
        assert any(s['end_src1'] for s in mine) and any(s['end_src2'] for s in mine), pair
    assert all(s['k'] == 1 for s in steps if (s['src1_buf'], s['src2_buf']) == (WBUF, WBUF))
    assert max(s['k'] for s in steps if s['src1_buf'] == WBUF) == 512
    assert min(cov['patterns'].values()) >= 12, cov['patterns']
    assert min(cov['offset_nonzero'].values()) >= 50 and min(cov['end_aligned'].values()) >= 10
    assert cov['multi_matmul_cases'] >= 40 and cov['max_matmuls_in_case'] >= 12
    assert min(cov['wrap_pos_elements'], cov['wrap_neg_elements'],
               cov['exact_int32_max_elements'], cov['exact_int32_min_elements']) > 0, cov
    assert cov['max_abs_single_matmul'] == 2**27   # 8192 x (-128 x -128)
    return cov


def write_vectors(path, vectors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    u32 = struct.Struct('<I')
    with path.open('wb') as f:
        f.write(MAGIC + u32.pack(VERSION) + u32.pack(len(vectors)))
        for case in vectors:
            encoded = case.name.encode('ascii')
            f.write(CASE_TAG + u32.pack(len(encoded)) + encoded + u32.pack(len(case.steps)))
            for step in case.steps:
                if step['kind'] == STEP_LOAD:
                    raw = step['raw']
                    f.write(struct.pack('<4I', STEP_LOAD, step['buf'], step['off'],
                                        len(raw) // ROW_BYTES) + raw)
                else:
                    f.write(struct.pack('<12I', STEP_MATMUL, step['m'], step['n'], step['k'],
                                        step['m_exact'], step['src1_buf'], step['src1_off'],
                                        step['src2_buf'], step['src2_off'], step['dst_buf'],
                                        step['dst_off'], step['flags']))
                    f.write(step['expected'].astype('<i4').tobytes())
    blob = path.read_bytes()
    if len(blob) > MAX_FILE_BYTES:
        raise ValueError(f'vector file is {len(blob)} bytes, over the {MAX_FILE_BYTES} budget')
    return hashlib.sha256(blob).hexdigest(), len(blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    vectors = cases()
    cov = coverage(vectors)
    cov['golden_checked_matmuls'] = golden_check(vectors)
    assert cov['golden_checked_matmuls'] == cov['matmuls']
    cov['sha256'], cov['file_bytes'] = write_vectors(args.out, vectors)
    cov['numpy'] = np.__version__
    cov['out'] = str(args.out)
    print(json.dumps(cov, sort_keys=True))


if __name__ == '__main__':
    main()
