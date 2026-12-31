// Common Verilator testbench infrastructure for TACCEL Phase 1.
//
// Provides:
//   - ClockGen: drives clk + rst_n
//   - AXI4SlaveModel: behavioral DRAM with instruction-write helpers
//   - run_until_halt(): drives simulation until done or fault or timeout
//
// Usage pattern:
//   auto tb = std::make_unique<Vtaccel_top>();
//   AXI4SlaveModel dram(1 << 24);  // 16 MB
//   dram.write_insn(tb, 0, NOP_WORD);
//   dram.write_insn(tb, 1, HALT_WORD);
//   reset(tb);
//   run_until_halt(tb, dram, /*timeout=*/1000);
//   assert(tb->done == 1);

#pragma once

#include "Vtaccel_top.h"
#include "Vtaccel_top___024root.h"
#include "verilated.h"
#include "verilated_vcd_c.h"
#include "tb_coverage.h"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include <string>
#include <array>
#include <algorithm>
#include <utility>

inline int sfu_round_half_even_fp32_scalar(float x) {
    // Saturate in the float domain BEFORE any integer cast. |x| >= 2^31 does
    // not fit the int result (2^31 narrowed to INT_MIN, so the caller's clamp
    // saturated with the wrong sign), and beyond 2^63 the long long cast below
    // is itself undefined. NaN has no integer value either: 0, the non-finite
    // requant contract.
    if (std::isnan(x))
        return 0;
    if (x >= 2147483648.0f)
        return std::numeric_limits<int>::max();
    if (x <= -2147483648.0f)
        return std::numeric_limits<int>::min();
    const long long floor_i = static_cast<long long>(std::floor(x));
    const float frac = x - static_cast<float>(floor_i);
    if (frac > 0.5f)
        return static_cast<int>(floor_i + 1);
    if (frac < 0.5f)
        return static_cast<int>(floor_i);
    if (floor_i & 1LL)
        return static_cast<int>(floor_i + 1);
    return static_cast<int>(floor_i);
}

extern "C" double sfu_fp32_round(double value_r) {
    return static_cast<double>(static_cast<float>(value_r));
}

extern "C" double sfu_fp32_add(double lhs_r, double rhs_r) {
    return static_cast<double>(static_cast<float>(static_cast<float>(lhs_r) + static_cast<float>(rhs_r)));
}

extern "C" double sfu_fp32_sub(double lhs_r, double rhs_r) {
    return static_cast<double>(static_cast<float>(static_cast<float>(lhs_r) - static_cast<float>(rhs_r)));
}

extern "C" double sfu_fp32_mul(double lhs_r, double rhs_r) {
    return static_cast<double>(static_cast<float>(static_cast<float>(lhs_r) * static_cast<float>(rhs_r)));
}

extern "C" double sfu_fp32_div(double lhs_r, double rhs_r) {
    return static_cast<double>(static_cast<float>(static_cast<float>(lhs_r) / static_cast<float>(rhs_r)));
}

extern "C" double sfu_fp32_exp(double value_r) {
    return static_cast<double>(static_cast<float>(std::exp(static_cast<float>(value_r))));
}

extern "C" double sfu_fp32_sqrt(double value_r) {
    return static_cast<double>(static_cast<float>(std::sqrt(static_cast<float>(value_r))));
}

extern "C" double sfu_fp32_gelu(double value_r) {
    const float x = static_cast<float>(value_r);
    const float inv_sqrt2 = 1.0f / std::sqrt(2.0f);
    const float y = x * 0.5f * (1.0f + std::erf(x * inv_sqrt2));
    return static_cast<double>(y);
}

extern "C" int sfu_fp32_quantize_i8(double value_r, double out_scale_r) {
    const float out_scale = static_cast<float>(out_scale_r);
    if (out_scale == 0.0f)
        return 0;
    // Option B non-finite requant contract (isa_generation_freeze.md §7
    // item 8, P6g/#110): NaN -> 0, +-inf -> +-127/-128. Kept consistent
    // with the synthesizable SV quantize_to_i8 and golden so DPI-backed
    // unit benches agree. Finite-overflow is saturated by the clamp below.
    if (std::isnan(value_r))
        return 0;
    if (std::isinf(value_r))
        return value_r > 0.0 ? 127 : -128;
    int q = sfu_round_half_even_fp32_scalar(static_cast<float>(value_r) / out_scale);
    q = std::clamp(q, -128, 127);
    return q;
}

// ---------------------------------------------------------------------------
// gen-2 FP32 opcode DPI helpers (frozen ISA, isa_generation_freeze.md).
// FP16 storage / FP32 datapath. These MUST match the golden model's
// numpy semantics exactly (read_fp16_tile / write_fp16_tile = IEEE-754
// half with round-half-to-even; gelu_new = tanh approximation, NOT the
// erf sfu_fp32_gelu used by the gen-1 INT8 path).
// ---------------------------------------------------------------------------

// FP16 <-> FP32/FP64 conversions. `_Float16` is only available on GCC 12+ /
// clang 15+. On older toolchains (e.g. GCC 9) we fall back to a portable
// integer soft-float16 that is BIT-EXACT to numpy's float16 semantics
// (round-half-to-even, subnormals, overflow->inf) — validated over all 65536
// halves + 8.3M float32 + 6.3M float64 incl. every tie case (see
// scratchpad/softf16.cpp). The golden model uses numpy, so the cosim
// byte-match self-checks these on every fp16 value the program produces.
#if defined(__FLT16_MANT_DIG__) || defined(__FLT16_MAX__)

// IEEE-754 half bit pattern -> FP32 (== numpy float16->float32, exact).
extern "C" double sfu_fp16_bits_to_fp32(int bits) {
    uint16_t h = static_cast<uint16_t>(bits & 0xFFFF);
    _Float16 hv;
    std::memcpy(&hv, &h, sizeof(hv));
    return static_cast<double>(static_cast<float>(hv));
}

// FP32 -> IEEE-754 half bit pattern (== numpy .astype(float16):
// round-half-to-even, subnormals, overflow -> inf).
extern "C" int sfu_fp32_to_fp16_bits(double value_r) {
    _Float16 hv = static_cast<_Float16>(static_cast<float>(value_r));
    uint16_t h;
    std::memcpy(&h, &hv, sizeof(h));
    return static_cast<int>(h);
}

// FP64 -> IEEE-754 half (single rounding, == numpy float16(python_float)).
// Distinct from sfu_fp32_to_fp16_bits which rounds via float32 first;
// MAX_ABS_REDUCE_FP32's 127.0/max_abs_eps is a float64 quotient that the
// golden casts directly to float16 (one rounding).
extern "C" int sfu_fp64_to_fp16_bits(double value_r) {
    _Float16 hv = static_cast<_Float16>(value_r);   // double -> half, 1 round
    uint16_t h;
    std::memcpy(&h, &hv, sizeof(h));
    return static_cast<int>(h);
}

#else  // ---- portable soft-float16 fallback (no _Float16 type) ----

// Round value = mant1 * 2^(E - mbits) (mant1 has the implicit leading 1 at bit
// `mbits`) to a half bit pattern, round-half-to-even.
static inline uint16_t tb_round_to_half(uint32_t sign16, int E, uint64_t mant1, int mbits) {
    int he = E + 15;  // biased half exponent
    if (he >= 0x1F) return static_cast<uint16_t>(sign16 | 0x7C00);  // overflow -> inf
    if (he <= 0) {  // subnormal / underflow
        int shift = (mbits - 10) + (1 - he);
        if (shift > 63) return static_cast<uint16_t>(sign16);
        uint64_t half = static_cast<uint64_t>(1) << (shift - 1);
        uint64_t frac = mant1 & ((static_cast<uint64_t>(1) << shift) - 1);
        uint16_t h = static_cast<uint16_t>(mant1 >> shift);
        if (frac > half || (frac == half && (h & 1))) h++;
        return static_cast<uint16_t>(sign16 | h);
    }
    int shift = mbits - 10;  // normal
    uint64_t half = static_cast<uint64_t>(1) << (shift - 1);
    uint64_t frac = mant1 & ((static_cast<uint64_t>(1) << shift) - 1);
    uint16_t hm = static_cast<uint16_t>((mant1 >> shift) & 0x3FF);
    uint16_t h  = static_cast<uint16_t>((he << 10) | hm);
    if (frac > half || (frac == half && (h & 1))) h++;  // carry into exp is natural
    return static_cast<uint16_t>(sign16 | h);
}

extern "C" double sfu_fp16_bits_to_fp32(int bits) {
    uint16_t hh = static_cast<uint16_t>(bits & 0xFFFF);
    uint32_t sign = static_cast<uint32_t>(hh & 0x8000) << 16;
    uint32_t exp  = (hh >> 10) & 0x1F;
    uint32_t mant = hh & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else {
            int e = 0;
            while ((mant & 0x400) == 0) { mant <<= 1; e++; }
            mant &= 0x3FF;
            f = sign | (static_cast<uint32_t>(113 - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out; std::memcpy(&out, &f, 4);
    return static_cast<double>(out);
}

extern "C" int sfu_fp32_to_fp16_bits(double value_r) {
    float fv = static_cast<float>(value_r);
    uint32_t f; std::memcpy(&f, &fv, 4);
    uint32_t sign16 = (f >> 16) & 0x8000;
    uint32_t be = (f >> 23) & 0xFF;
    uint32_t mant = f & 0x7FFFFF;
    if (be == 0xFF) return static_cast<int>(sign16 | (mant ? 0x7E00 : 0x7C00));
    if (be == 0) {
        if (mant == 0) return static_cast<int>(sign16);
        return static_cast<int>(tb_round_to_half(sign16, -126, mant, 23));
    }
    return static_cast<int>(tb_round_to_half(sign16, static_cast<int>(be) - 127,
                                             static_cast<uint64_t>(mant) | 0x800000u, 23));
}

extern "C" int sfu_fp64_to_fp16_bits(double value_r) {
    uint64_t f; std::memcpy(&f, &value_r, 8);
    uint32_t sign16 = static_cast<uint32_t>((f >> 48) & 0x8000);
    uint32_t be = static_cast<uint32_t>((f >> 52) & 0x7FF);
    uint64_t mant = f & 0xFFFFFFFFFFFFFull;
    if (be == 0x7FF) return static_cast<int>(sign16 | (mant ? 0x7E00 : 0x7C00));
    if (be == 0) {
        if (mant == 0) return static_cast<int>(sign16);
        return static_cast<int>(tb_round_to_half(sign16, -1022, mant, 52));
    }
    return static_cast<int>(tb_round_to_half(sign16, static_cast<int>(be) - 1023,
                                             mant | (static_cast<uint64_t>(1) << 52), 52));
}

#endif  // _Float16 availability

// gelu_new (tanh) in FP32 — matches golden _exec_gelu_fp32 (0x1B):
//   x*0.5*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
extern "C" double sfu_fp32_gelu_new(double value_r) {
    const float x = static_cast<float>(value_r);
    const float k = 0.7978845608028654f;            // sqrt(2/pi)
    // numpy `xf ** 3` is np.power = powf(x,3), NOT x*x*x — they differ in
    // FP32 and the difference propagates through tanh (3 fp16 ULP observed).
    const float x3 = std::pow(x, 3.0f);
    const float inner = k * (x + 0.044715f * x3);
    const float y = x * 0.5f * (1.0f + std::tanh(inner));
    return static_cast<double>(y);
}

// ============================================================================
// ISA helper: build 64-bit big-endian instruction words
// (Matches software/taccel/isa/encoding.py exactly)
// ============================================================================
namespace insn {

constexpr int OPCODE_SHIFT      = 59;
constexpr int R_SRC1_BUF_SHIFT  = 57;
constexpr int R_SRC1_OFF_SHIFT  = 41;
constexpr int R_SRC2_BUF_SHIFT  = 39;
constexpr int R_SRC2_OFF_SHIFT  = 23;
constexpr int R_DST_BUF_SHIFT   = 21;
constexpr int R_DST_OFF_SHIFT   = 5;
constexpr int R_SREG_SHIFT      = 1;
constexpr int R_FLAGS_SHIFT     = 0;

constexpr int M_BUF_ID_SHIFT    = 57;
constexpr int M_SRAM_OFF_SHIFT  = 41;
constexpr int M_XFER_LEN_SHIFT  = 25;
constexpr int M_ADDR_REG_SHIFT  = 23;
constexpr int M_DRAM_OFF_SHIFT  = 7;

constexpr int B_SRC_BUF_SHIFT   = 57;
constexpr int B_SRC_OFF_SHIFT   = 41;
constexpr int B_DST_BUF_SHIFT   = 39;
constexpr int B_DST_OFF_SHIFT   = 23;
constexpr int B_LENGTH_SHIFT    = 7;
constexpr int B_SRC_ROWS_SHIFT  = 1;
constexpr int B_TRANSPOSE_SHIFT = 0;

constexpr int A_ADDR_REG_SHIFT  = 57;
constexpr int A_IMM28_SHIFT     = 29;

constexpr int C_M_SHIFT         = 49;
constexpr int C_N_SHIFT         = 39;
constexpr int C_K_SHIFT         = 29;

constexpr int ATTN_QUERY_ROW_BASE_SHIFT = 47;
constexpr int ATTN_VALID_KV_LEN_SHIFT   = 35;
constexpr int ATTN_MODE_SHIFT           = 33;

constexpr int SS_SREG_SHIFT     = 55;
constexpr int SS_SRC_MODE_SHIFT = 53;
constexpr int SS_IMM16_SHIFT    = 37;
constexpr int SYNC_MASK_SHIFT   = 56;

constexpr uint64_t NOP()         { return uint64_t(0x00) << OPCODE_SHIFT; }
constexpr uint64_t HALT()        { return uint64_t(0x01) << OPCODE_SHIFT; }
inline    uint64_t SYNC(uint8_t mask) {
    return (uint64_t(0x02) << OPCODE_SHIFT) |
           (uint64_t(mask & 0x7) << SYNC_MASK_SHIFT);
}
inline uint64_t CONFIG_TILE(int M, int N, int K) {
    assert(M >= 1 && M <= 1024 && N >= 1 && N <= 1024 && K >= 1 && K <= 1024);
    return (uint64_t(0x03) << OPCODE_SHIFT)   |
           (uint64_t(M-1)  << C_M_SHIFT)      |
           (uint64_t(N-1)  << C_N_SHIFT)      |
           (uint64_t(K-1)  << C_K_SHIFT);
}
inline uint64_t CONFIG_ATTN(int query_row_base, int valid_kv_len, int mode) {
    assert(query_row_base >= 0 && query_row_base <= 4095);
    assert(valid_kv_len >= 0 && valid_kv_len <= 4095);
    assert(mode >= 0 && mode <= 3);
    return (uint64_t(0x14) << OPCODE_SHIFT) |
           (uint64_t(query_row_base & 0xFFF) << ATTN_QUERY_ROW_BASE_SHIFT) |
           (uint64_t(valid_kv_len & 0xFFF)   << ATTN_VALID_KV_LEN_SHIFT) |
           (uint64_t(mode & 0x3)             << ATTN_MODE_SHIFT);
}
inline uint64_t SET_SCALE(int sreg, uint16_t fp16_val, int src_mode = 0) {
    return (uint64_t(0x04)        << OPCODE_SHIFT)   |
           (uint64_t(sreg & 0xF)  << SS_SREG_SHIFT)  |
           (uint64_t(src_mode&3)  << SS_SRC_MODE_SHIFT) |
           (uint64_t(fp16_val)    << SS_IMM16_SHIFT);
}
inline uint64_t SET_ADDR_LO(int reg, uint32_t imm28) {
    return (uint64_t(0x05) << OPCODE_SHIFT) |
           (uint64_t(reg & 3) << A_ADDR_REG_SHIFT) |
           (uint64_t(imm28 & 0xFFFFFFF) << A_IMM28_SHIFT);
}
inline uint64_t SET_ADDR_HI(int reg, uint32_t imm28) {
    return (uint64_t(0x06) << OPCODE_SHIFT) |
           (uint64_t(reg & 3) << A_ADDR_REG_SHIFT) |
           (uint64_t(imm28 & 0xFFFFFFF) << A_IMM28_SHIFT);
}
inline uint64_t LOAD(int buf_id, int sram_off, int xfer_len,
                     int addr_reg, int dram_off) {
    return (uint64_t(0x07)       << OPCODE_SHIFT)  |
           (uint64_t(buf_id&3)   << M_BUF_ID_SHIFT)  |
           (uint64_t(sram_off)   << M_SRAM_OFF_SHIFT) |
           (uint64_t(xfer_len)   << M_XFER_LEN_SHIFT) |
           (uint64_t(addr_reg&3) << M_ADDR_REG_SHIFT) |
           (uint64_t(dram_off)   << M_DRAM_OFF_SHIFT);
}
// Lever D: transposed LOAD. transpose bit → M_FLAGS[0]; cols_log2 → the
// reserved M_STRIDE_LOG2 field [6:3]. C = 16 << cols_log2.
inline uint64_t LOAD_T(int buf_id, int sram_off, int xfer_len,
                       int addr_reg, int dram_off, int cols_log2) {
    return LOAD(buf_id, sram_off, xfer_len, addr_reg, dram_off) |
           (uint64_t(cols_log2 & 0xF) << 3) |   // M_STRIDE_LOG2_SHIFT
           (uint64_t(1) << 0);                  // M_FLAGS_SHIFT (transpose)
}
inline uint64_t STORE(int buf_id, int sram_off, int xfer_len,
                      int addr_reg, int dram_off) {
    return (uint64_t(0x08)       << OPCODE_SHIFT)    |
           (uint64_t(buf_id&3)   << M_BUF_ID_SHIFT)  |
           (uint64_t(sram_off)   << M_SRAM_OFF_SHIFT) |
           (uint64_t(xfer_len)   << M_XFER_LEN_SHIFT) |
           (uint64_t(addr_reg&3) << M_ADDR_REG_SHIFT) |
           (uint64_t(dram_off)   << M_DRAM_OFF_SHIFT);
}
inline uint64_t BUF_COPY(int src_buf, int src_off, int dst_buf, int dst_off,
                         int length, int src_rows, int transpose = 0) {
    return (uint64_t(0x09)        << OPCODE_SHIFT)      |
           (uint64_t(src_buf & 3) << B_SRC_BUF_SHIFT)   |
           (uint64_t(src_off)     << B_SRC_OFF_SHIFT)   |
           (uint64_t(dst_buf & 3) << B_DST_BUF_SHIFT)   |
           (uint64_t(dst_off)     << B_DST_OFF_SHIFT)   |
           (uint64_t(length)      << B_LENGTH_SHIFT)    |
           (uint64_t(src_rows)    << B_SRC_ROWS_SHIFT)  |
           (uint64_t(transpose & 1) << B_TRANSPOSE_SHIFT);
}
inline uint64_t R_TYPE(int opcode, int src1_buf, int src1_off, int src2_buf,
                       int src2_off, int dst_buf, int dst_off, int sreg,
                       int flags = 0) {
    return (uint64_t(opcode & 0x1F) << OPCODE_SHIFT)   |
           (uint64_t(src1_buf & 3)  << R_SRC1_BUF_SHIFT) |
           (uint64_t(src1_off)      << R_SRC1_OFF_SHIFT) |
           (uint64_t(src2_buf & 3)  << R_SRC2_BUF_SHIFT) |
           (uint64_t(src2_off)      << R_SRC2_OFF_SHIFT) |
           (uint64_t(dst_buf & 3)   << R_DST_BUF_SHIFT) |
           (uint64_t(dst_off)       << R_DST_OFF_SHIFT) |
           (uint64_t(sreg & 0xF)    << R_SREG_SHIFT) |
           (uint64_t(flags & 1)     << R_FLAGS_SHIFT);
}
inline uint64_t MATMUL(int src1_buf, int src1_off, int src2_buf, int src2_off,
                       int dst_buf, int dst_off, int sreg, int flags = 0) {
    return R_TYPE(0x0A, src1_buf, src1_off, src2_buf, src2_off, dst_buf, dst_off, sreg, flags);
}
inline uint64_t REQUANT(int src1_buf, int src1_off, int dst_buf, int dst_off,
                        int sreg, int flags = 0) {
    return R_TYPE(0x0B, src1_buf, src1_off, 0, 0, dst_buf, dst_off, sreg, flags);
}
inline uint64_t REQUANT_PC(int src1_buf, int src1_off, int src2_buf, int src2_off,
                           int dst_buf, int dst_off, int sreg, int flags = 0) {
    return R_TYPE(0x11, src1_buf, src1_off, src2_buf, src2_off, dst_buf, dst_off, sreg, flags);
}
inline uint64_t SCALE_MUL(int src1_buf, int src1_off, int dst_buf, int dst_off,
                          int sreg, int flags = 0) {
    return R_TYPE(0x0C, src1_buf, src1_off, 0, 0, dst_buf, dst_off, sreg, flags);
}
inline uint64_t VADD(int src1_buf, int src1_off, int src2_buf, int src2_off,
                     int dst_buf, int dst_off, int sreg, int flags = 0) {
    return R_TYPE(0x0D, src1_buf, src1_off, src2_buf, src2_off, dst_buf, dst_off, sreg, flags);
}
inline uint64_t DEQUANT_ADD(int src1_buf, int src1_off, int src2_buf, int src2_off,
                            int dst_buf, int dst_off, int sreg, int flags = 0) {
    return R_TYPE(0x13, src1_buf, src1_off, src2_buf, src2_off, dst_buf, dst_off, sreg, flags);
}

// Illegal opcode for fault tests. Under the frozen gen-2 ISA only 0x1C
// (SOFTMAX_FP32) is reserved/illegal; 0x17-0x1B / 0x1D-0x1F are legal gen-2
// FP32 opcodes (see software/docs/isa_generation_freeze.md).
constexpr uint64_t ILLEGAL_OP() { return uint64_t(0x1C) << OPCODE_SHIFT; }

} // namespace insn

// ============================================================================
// AXI4 slave model: behavioral DRAM
// ============================================================================
class AXI4SlaveModel {
public:
    struct ReadInjection {
        uint64_t beat_idx;
        int resp;
        int force_last;
    };

    struct BrespInjection {
        uint64_t resp_idx;
        int resp;
    };

    struct ReadAddrInjection {
        uint64_t addr;
        int resp;
        int force_last;
    };

    explicit AXI4SlaveModel(size_t size_bytes)
        : mem_(static_cast<uint8_t*>(std::calloc(size_bytes, 1)), &std::free),
          size_(size_bytes), pending_valid_(false), pending_addr_(0),
          pending_timer_(0), r_valid_(false),
          aw_pending_(false), aw_addr_(0), aw_len_(0), w_beat_cnt_(0),
          b_pending_(false), next_r_resp_(0), next_r_last_override_(-1),
          next_b_resp_(0), active_b_resp_(0), read_beat_count_(0),
          read_emit_count_(0), bresp_emit_count_(0)
    {
        // calloc lets the host map untouched DRAM gaps to zero pages.
        if (size_bytes && !mem_) throw std::bad_alloc();
    }

    // Write a big-endian 64-bit instruction word at instruction index pc_idx
    void write_insn(int pc_idx, uint64_t word) {
        size_t base = (size_t)pc_idx * 8;
        assert(base + 7 < size_);
        mem_[base+0] = (word >> 56) & 0xFF;
        mem_[base+1] = (word >> 48) & 0xFF;
        mem_[base+2] = (word >> 40) & 0xFF;
        mem_[base+3] = (word >> 32) & 0xFF;
        mem_[base+4] = (word >> 24) & 0xFF;
        mem_[base+5] = (word >> 16) & 0xFF;
        mem_[base+6] = (word >>  8) & 0xFF;
        mem_[base+7] = (word >>  0) & 0xFF;
    }

    // Write a program sequence starting at instruction 0
    void write_program(const std::vector<uint64_t>& insns) {
        for (size_t i = 0; i < insns.size(); i++)
            write_insn((int)i, insns[i]);
    }

    void inject_next_read(int resp, int force_last = -1) {
        next_r_resp_ = resp & 0x3;
        next_r_last_override_ = force_last;
    }

    void inject_next_bresp(int resp) {
        next_b_resp_ = resp & 0x3;
    }

    void inject_read_at(uint64_t beat_idx, int resp, int force_last = -1) {
        scheduled_read_injections_.push_back(ReadInjection{beat_idx, resp & 0x3, force_last});
        std::sort(
            scheduled_read_injections_.begin(),
            scheduled_read_injections_.end(),
            [](const ReadInjection& lhs, const ReadInjection& rhs) {
                return lhs.beat_idx < rhs.beat_idx;
            }
        );
    }

    void inject_bresp_at(uint64_t resp_idx, int resp) {
        scheduled_bresp_injections_.push_back(BrespInjection{resp_idx, resp & 0x3});
        std::sort(
            scheduled_bresp_injections_.begin(),
            scheduled_bresp_injections_.end(),
            [](const BrespInjection& lhs, const BrespInjection& rhs) {
                return lhs.resp_idx < rhs.resp_idx;
            }
        );
    }

    void inject_read_addr(uint64_t addr, int resp, int force_last = -1) {
        scheduled_read_addr_injections_.push_back(ReadAddrInjection{addr, resp & 0x3, force_last});
    }

    // DRAM has a fixed size for the lifetime of the model. Program loaders
    // and dumps can transfer a checked region without allocating another image.
    const uint8_t* data_at(size_t addr, size_t len) const {
        if (addr > size_ || len > size_ - addr)
            throw std::out_of_range("DRAM range exceeds simulated DRAM size");
        return mem_.get() + addr;
    }

    uint8_t* data_at(size_t addr, size_t len) {
        return const_cast<uint8_t*>(std::as_const(*this).data_at(addr, len));
    }

    // Write raw bytes at byte address
    void write_bytes(size_t addr, const uint8_t* data, size_t len) {
        if (len) std::memcpy(data_at(addr, len), data, len);
    }

    uint8_t read_byte(size_t addr) const {
        assert(addr < size_);
        return mem_[addr];
    }

    size_t size() const {
        return size_;
    }

    const std::vector<uint64_t>& read_addr_log() const {
        return read_addr_log_;
    }

    const std::vector<int>& read_len_log() const {
        return read_len_log_;
    }

    // DMA unit tests inspect each burst. The program runner needs only counters.
    void set_read_logging(bool enabled) { log_reads_ = enabled; }

    uint64_t read_beat_count() const {
        return read_beat_count_;
    }

    // Measurement knob (default OFF — committed behavior unchanged). When set,
    // the R channel streams burst beats back-to-back at 1 beat/cycle (R_VALID
    // stays high across accepts), modelling an ideal full-bandwidth AXI slave
    // instead of the default ~2.66 cyc/beat pacing. Used to establish the
    // honest-memory-BW cycle count; NOT a chip change.
    void set_fast_beats(bool v) { fast_beats_ = v; }

    // T0.1 DRAM-bandwidth model knob. `n` = cycles per read beat in steady
    // state (1 = back-to-back, the `--fast-beats` ideal where bandwidth SCALES
    // with the core clock; N>1 = N cycles/beat, i.e. a FIXED-rate memory whose
    // throughput does NOT rise with fmax). 0 = unset (legacy fast_beats_/default
    // pacing). This exists so the plan's fixed-GB/s sensitivity is SIMULABLE,
    // not implicit — the pinned model is scales-with-clock (interval 1).
    void set_beat_interval(int n) { beat_interval_ = n; }

    // Drive AXI slave outputs given DUT's master outputs (call every cycle).
    // Handles AR/R (reads, single-beat model) and AW/W/B (writes, multi-beat).
    void tick(Vtaccel_top* dut, int latency = 2) {
        // ----------------------------------------------------------------
        // AR channel: accept one outstanding read request at a time
        // ----------------------------------------------------------------
        dut->m_axi_ar_ready = 1;
        if (dut->m_axi_ar_valid && !pending_valid_) {
            uint64_t aligned = (uint64_t)dut->m_axi_ar_addr & ~uint64_t(0xF);
            pending_addr_    = aligned;
            pending_ar_len_  = dut->m_axi_ar_len;   // burst beat count - 1
            pending_beat_    = 0;
            pending_timer_   = latency;
            pending_valid_   = true;
            if (log_reads_) {
                read_addr_log_.push_back(aligned);
                read_len_log_.push_back(pending_ar_len_);
            }
        }

        // ----------------------------------------------------------------
        // R channel: serve one beat per call when timer fires
        // ----------------------------------------------------------------
        // Build + drive the response for the current pending_beat_. Advances
        // pending_beat_/read_emit_count_ and clears pending_valid_ on the last
        // beat. Factored out so the back-to-back streaming path (fast_beats_)
        // can re-emit in the same tick a beat is accepted.
        auto emit_beat = [&]() {
            uint64_t beat_addr = pending_addr_ + (uint64_t)pending_beat_ * 16;
            uint32_t* rdata = dut->m_axi_r_data.data();
            // On little-endian hosts a complete AXI beat already has the
            // four-word wire layout. Partial reads must still zero-fill.
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            if (beat_addr <= size_ && size_ - beat_addr >= 16) {
                std::memcpy(rdata, mem_.get() + beat_addr, 16);
            } else
#endif
            {
                std::fill_n(rdata, 4, 0u);
                for (int b = 0; b < 16 && beat_addr+b < size_; ++b)
                    rdata[b/4] |= uint32_t(mem_[beat_addr+b]) << ((b%4)*8);
            }

            bool is_last = (pending_beat_ >= (int)pending_ar_len_);
            int resp = next_r_resp_;
            int force_last = next_r_last_override_;
            for (auto it = scheduled_read_addr_injections_.begin();
                 it != scheduled_read_addr_injections_.end(); ++it) {
                if (it->addr == beat_addr) {
                    resp = it->resp;
                    force_last = it->force_last;
                    scheduled_read_addr_injections_.erase(it);
                    break;
                }
            }
            if (!scheduled_read_injections_.empty() &&
                scheduled_read_injections_.front().beat_idx == read_emit_count_) {
                resp = scheduled_read_injections_.front().resp;
                force_last = scheduled_read_injections_.front().force_last;
                scheduled_read_injections_.erase(scheduled_read_injections_.begin());
            }
            if (force_last >= 0)
                is_last = (force_last != 0);
            dut->m_axi_r_valid = 1;
            dut->m_axi_r_last  = is_last ? 1 : 0;
            dut->m_axi_r_resp  = resp;
            r_valid_           = true;
            pending_beat_++;
            read_emit_count_++;
            next_r_resp_ = 0;
            next_r_last_override_ = -1;
            if (is_last)
                pending_valid_ = false;
        };

        if (r_valid_) {
            if (dut->m_axi_r_ready) {
                read_beat_count_++;
                bool more = (pending_beat_ <= (int)pending_ar_len_);
                // Inter-beat gap in cycles. beat_interval_ (T0.1) overrides when
                // set: interval 1 => gap 0 (back-to-back, BW scales with clock);
                // interval N => gap N-1 (fixed-rate DRAM). Legacy: fast_beats_
                // => gap 0, default => gap 1 (~2 cyc/beat).
                const int gap = (beat_interval_ > 0) ? (beat_interval_ - 1)
                                                     : (fast_beats_ ? 0 : 1);
                if (gap == 0 && more && pending_valid_) {
                    emit_beat();  // no bubble: stream the next beat this cycle
                } else {
                    r_valid_           = false;
                    dut->m_axi_r_valid = 0;
                    dut->m_axi_r_last  = 0;
                    if (more) {
                        pending_timer_ = gap;  // gap cycles until the next beat
                    }
                }
            }
        } else if (pending_valid_) {
            if (pending_timer_ > 0) {
                pending_timer_--;
            } else {
                emit_beat();
            }
        }

        // ----------------------------------------------------------------
        // AW channel: accept write address
        // ----------------------------------------------------------------
        dut->m_axi_aw_ready = 1;
        if (dut->m_axi_aw_valid && !aw_pending_) {
            aw_addr_    = (uint64_t)dut->m_axi_aw_addr;
            aw_len_     = dut->m_axi_aw_len;
            w_beat_cnt_ = 0;
            aw_pending_ = true;
        }

        // ----------------------------------------------------------------
        // W channel: accept write data beats
        // ----------------------------------------------------------------
        if (aw_pending_) {
            dut->m_axi_w_ready = 1;
            if (dut->m_axi_w_valid) {
                // Write 16 bytes to memory
                uint64_t beat_addr = aw_addr_ + (uint64_t)w_beat_cnt_ * 16;
                uint32_t* wdata = dut->m_axi_w_data.data();
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
                if (beat_addr <= size_ && size_ - beat_addr >= 16) {
                    std::memcpy(mem_.get() + beat_addr, wdata, 16);
                } else
#endif
                {
                    for (int b = 0; b < 16 && beat_addr+b < size_; ++b)
                        mem_[beat_addr+b] = uint8_t(wdata[b/4] >> ((b%4)*8));
                }
                bool last = dut->m_axi_w_last || (w_beat_cnt_ >= (int)aw_len_);
                w_beat_cnt_++;
                if (last) {
                    aw_pending_ = false;
                    b_pending_  = true;
                    active_b_resp_ = next_b_resp_;
                    if (!scheduled_bresp_injections_.empty() &&
                        scheduled_bresp_injections_.front().resp_idx == bresp_emit_count_) {
                        active_b_resp_ = scheduled_bresp_injections_.front().resp;
                        scheduled_bresp_injections_.erase(scheduled_bresp_injections_.begin());
                    }
                    next_b_resp_ = 0;
                    bresp_emit_count_++;
                    // Keep w_ready=1 this cycle so DUT sees it on posedge;
                    // the else branch below will clear it next cycle.
                }
            }
        } else {
            dut->m_axi_w_ready = 0;
        }

        // ----------------------------------------------------------------
        // B channel: send write response
        // ----------------------------------------------------------------
        if (b_pending_) {
            dut->m_axi_b_valid = 1;
            dut->m_axi_b_resp  = active_b_resp_;
            if (dut->m_axi_b_ready) {
                b_pending_ = false;
                // Keep b_valid=1 this cycle so DUT sees it on posedge;
                // the else branch below will clear it next cycle.
            }
        } else {
            dut->m_axi_b_valid = 0;
            dut->m_axi_b_resp  = 0;
        }
    }

private:
    std::unique_ptr<uint8_t[], decltype(&std::free)> mem_;
    size_t size_;
    // Read state
    bool     pending_valid_;
    uint64_t pending_addr_;
    int      pending_ar_len_;
    int      pending_beat_;
    int      pending_timer_;
    bool     r_valid_;
    bool     fast_beats_ = false;   // 1-beat/cycle streaming (measurement knob)
    int      beat_interval_ = 0;    // T0.1: cycles/read-beat (0=unset; 1=fast; N=fixed-rate DRAM)
    // Write state
    bool     aw_pending_;
    uint64_t aw_addr_;
    int      aw_len_;
    int      w_beat_cnt_;
    bool     b_pending_;
    int      next_r_resp_;
    int      next_r_last_override_;
    int      next_b_resp_;
    int      active_b_resp_;
    uint64_t read_beat_count_;
    uint64_t read_emit_count_;
    uint64_t bresp_emit_count_;
    bool log_reads_ = true;
    std::vector<uint64_t> read_addr_log_;
    std::vector<int> read_len_log_;
    std::vector<ReadInjection> scheduled_read_injections_;
    std::vector<ReadAddrInjection> scheduled_read_addr_injections_;
    std::vector<BrespInjection> scheduled_bresp_injections_;
};

// ============================================================================
// Simulation helpers
// ============================================================================

// Apply reset for n cycles
inline void do_reset(Vtaccel_top* dut, int cycles = 10) {
    dut->rst_n = 0;
    dut->start = 0;
    // Drive every slave-side AXI input to idle. AXI4SlaveModel::tick() only
    // writes R/B/W-ready when it has a beat to deliver, so until then these
    // inputs would keep their power-up value: 0 in a normal build, but random
    // under `make verify-xinit`, where a stale m_axi_r_valid=1 hands the DUT a
    // phantom R beat for its first AR.
    dut->m_axi_ar_ready = 0;
    dut->m_axi_r_valid  = 0;
    dut->m_axi_r_last   = 0;
    dut->m_axi_r_resp   = 0;
    for (int w = 0; w < 4; ++w) dut->m_axi_r_data[w] = 0;
    dut->m_axi_aw_ready = 0;
    dut->m_axi_w_ready  = 0;
    dut->m_axi_b_valid  = 0;
    dut->m_axi_b_resp   = 0;
    for (int i = 0; i < cycles; i++) {
        dut->clk = 0; dut->eval();
        dut->clk = 1; dut->eval();
    }
    dut->rst_n = 1;
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

// Tick one clock cycle, driving AXI slave
inline void tick(Vtaccel_top* dut, AXI4SlaveModel& dram, int latency = 2) {
    // Sample outputs on negedge (after posedge registered)
    dut->clk = 0;
    dut->eval();
    dram.tick(dut, latency);  // update slave combinational outputs
    dut->eval();

    dut->clk = 1;
    dut->eval();
}

template <typename NegedgeObserver>
inline void tick_with_negedge_observer(
    Vtaccel_top* dut,
    AXI4SlaveModel& dram,
    NegedgeObserver&& observe_negedge,
    int latency = 2) {
    dut->clk = 0;
    dut->eval();
    dram.tick(dut, latency);
    dut->eval();
    observe_negedge();

    dut->clk = 1;
    dut->eval();
}

// Run until done or fault; returns cycle count
inline int run_until_halt(Vtaccel_top* dut, AXI4SlaveModel& dram,
                           int timeout = 100000, int latency = 2) {
    for (int i = 0; i < timeout; i++) {
        tick(dut, dram, latency);
        if (dut->done || dut->fault)
            return i + 1;
    }
    throw std::runtime_error("Simulation timeout: DUT did not halt");
}

namespace tbutil {

constexpr int BUF_ABUF_ID  = 0;
constexpr int BUF_WBUF_ID  = 1;
constexpr int BUF_ACCUM_ID = 2;

struct SimHarness {
    // ModelPtr = unique_ptr whose deleter flushes coverage (tb_coverage.h)
    // before the model is destroyed. Keep SimHarness free of a user-declared
    // destructor: it is returned by value (test_addr_raw_hazard).
    tbcov::ModelPtr<Vtaccel_top> dut;
    AXI4SlaveModel dram;

    explicit SimHarness(size_t dram_size = 16 * 1024 * 1024)
        : dut(tbcov::make_model<Vtaccel_top>()), dram(dram_size) {
        do_reset(dut.get());
    }

    void load(const std::vector<uint64_t>& prog) {
        dram.write_program(prog);
    }

    void start_once(int latency = 2) {
        dut->start = 1;
        tick(dut.get(), dram, latency);
        dut->start = 0;
    }

    void start(int latency = 2) {
        start_once(latency);
    }

    void step(int cycles = 1, int latency = 2) {
        for (int i = 0; i < cycles; ++i)
            tick(dut.get(), dram, latency);
    }

    int run(int timeout = 100000, int latency = 2) {
        start_once(latency);
        return run_until_halt(dut.get(), dram, timeout, latency);
    }
};

inline VlWide<4>* sram_row_ptr(Vtaccel_top* dut, int buf_id, int row) {
    auto* r = dut->rootp;
    switch (buf_id) {
        // Step B (2026-05-26 RTL restructure): sram_dp.sv became a target-
        // dispatch wrapper around `sram_dp_inferred` (instance name u_impl),
        // so the flat path to the inferred BRAM `mem` array gained one level.
        case BUF_ABUF_ID:  return &r->taccel_top__DOT__u_sram__DOT__u_abuf__DOT__u_impl__DOT__mem[row];
        case BUF_WBUF_ID:  return &r->taccel_top__DOT__u_sram__DOT__u_wbuf__DOT__u_impl__DOT__mem[row];
        case BUF_ACCUM_ID: return &r->taccel_top__DOT__u_sram__DOT__u_accum__DOT__u_impl__DOT__mem[row];
        default: std::abort();
    }
}

inline const VlWide<4>* sram_row_ptr_const(Vtaccel_top* dut, int buf_id, int row) {
    return sram_row_ptr(dut, buf_id, row);
}

inline void sram_write_row(Vtaccel_top* dut, int buf_id, int row, const uint8_t data[16]) {
    VlWide<4>* mem = sram_row_ptr(dut, buf_id, row);
    for (int w = 0; w < 4; ++w) {
        (*mem)[w] = (uint32_t(data[w * 4 + 0])      ) |
                    (uint32_t(data[w * 4 + 1]) <<  8) |
                    (uint32_t(data[w * 4 + 2]) << 16) |
                    (uint32_t(data[w * 4 + 3]) << 24);
    }
}

inline void sram_read_row(Vtaccel_top* dut, int buf_id, int row, uint8_t out[16]) {
    const VlWide<4>* mem = sram_row_ptr_const(dut, buf_id, row);
    for (int w = 0; w < 4; ++w) {
        uint32_t word = (*mem)[w];
        out[w * 4 + 0] = uint8_t((word >> 0) & 0xFF);
        out[w * 4 + 1] = uint8_t((word >> 8) & 0xFF);
        out[w * 4 + 2] = uint8_t((word >> 16) & 0xFF);
        out[w * 4 + 3] = uint8_t((word >> 24) & 0xFF);
    }
}

inline void sram_write_bytes(Vtaccel_top* dut, int buf_id, size_t byte_off,
                             const std::vector<uint8_t>& data) {
    size_t pos = 0;
    while (pos < data.size()) {
        int row = int((byte_off + pos) / 16);
        int lane = int((byte_off + pos) % 16);
        int take = int(std::min<size_t>(16 - lane, data.size() - pos));
        uint8_t tmp[16];
        sram_read_row(dut, buf_id, row, tmp);
        for (int i = 0; i < take; ++i)
            tmp[lane + i] = data[pos + size_t(i)];
        sram_write_row(dut, buf_id, row, tmp);
        pos += size_t(take);
    }
}

inline std::vector<uint8_t> sram_read_bytes(Vtaccel_top* dut, int buf_id,
                                            size_t byte_off, size_t len) {
    std::vector<uint8_t> out(len);
    size_t pos = 0;
    while (pos < len) {
        int row = int((byte_off + pos) / 16);
        int lane = int((byte_off + pos) % 16);
        int take = int(std::min<size_t>(16 - lane, len - pos));
        uint8_t tmp[16];
        sram_read_row(dut, buf_id, row, tmp);
        for (int i = 0; i < take; ++i)
            out[pos + size_t(i)] = tmp[lane + i];
        pos += size_t(take);
    }
    return out;
}

// Read ACCUM buffer in logical row-major order.
//
// The RTL systolic drain stores results in a tile-major physical layout:
//   physical_row = m * M_stride + n_tile * 4 + col_group
// where M_stride = mem_cols / 4 = N_tiles * 4.
//
// This function reads all needed physical rows and rearranges them into the
// logical (rows, cols) row-major layout matching the golden model's flat int32
// array. Returns logical_rows * logical_cols * 4 bytes, little-endian int32.
inline std::vector<uint8_t> accum_read_logical_i32(
    Vtaccel_top* dut,
    int offset_units, int mem_cols,
    int logical_rows, int logical_cols
) {
    if (mem_cols < 16 || (mem_cols % 16) != 0) {
        throw std::runtime_error(
            "accum_read_logical_i32: mem_cols=" + std::to_string(mem_cols) +
            " must be a positive multiple of 16");
    }
    const int m_stride = mem_cols / 4;  // N_tiles * 4 physical rows per logical row
    const size_t total_phys_rows = size_t(logical_rows) * size_t(m_stride);
    const size_t phys_start = size_t(offset_units) * 16u;

    // One contiguous read covering all needed physical rows
    const auto phys = sram_read_bytes(dut, BUF_ACCUM_ID,
                                      phys_start,
                                      total_phys_rows * 16u);

    // Rearrange from tile-major to logical row-major
    const size_t out_bytes = size_t(logical_rows) * size_t(logical_cols) * 4u;
    std::vector<uint8_t> out(out_bytes, 0);

    for (int m = 0; m < logical_rows; m++) {
        for (int n = 0; n < logical_cols; n++) {
            const int n_tile      = n / 16;
            const int col_in_tile = n % 16;
            const int col_group   = col_in_tile / 4;
            const int col_in_grp  = col_in_tile % 4;
            const int phys_row    = m * m_stride + n_tile * 4 + col_group;
            const size_t phys_off = size_t(phys_row) * 16u + size_t(col_in_grp) * 4u;
            const size_t log_off  = (size_t(m) * size_t(logical_cols) + size_t(n)) * 4u;
            out[log_off + 0] = phys[phys_off + 0];
            out[log_off + 1] = phys[phys_off + 1];
            out[log_off + 2] = phys[phys_off + 2];
            out[log_off + 3] = phys[phys_off + 3];
        }
    }
    return out;
}

// Read a tile-padded int8 buffer (ABUF, WBUF) in logical row-major order.
//
// SFU operations (SOFTMAX, LAYERNORM, GELU) store results using a row-tile
// layout:  physical_row = m * n_tiles + n / 16,  byte_offset = n % 16
// where n_tiles = mem_cols / 16.  When logical_cols is not a multiple of 16
// the last tile of each row contains padding that must be skipped.
//
// This function reads all needed physical rows and extracts only the valid
// logical elements.  Returns logical_rows * logical_cols bytes.
// When mem_cols == logical_cols the result is identical to a plain flat read.
inline std::vector<uint8_t> sfu_read_logical_i8(
    Vtaccel_top* dut,
    int buf_id,
    int offset_units, int mem_cols,
    int logical_rows, int logical_cols
) {
    if (mem_cols < 16 || (mem_cols % 16) != 0) {
        throw std::runtime_error(
            "sfu_read_logical_i8: mem_cols=" + std::to_string(mem_cols) +
            " must be a positive multiple of 16");
    }
    const int n_tiles = mem_cols / 16;
    const size_t total_phys_rows = size_t(logical_rows) * size_t(n_tiles);
    const size_t phys_start = size_t(offset_units) * 16u;

    const auto phys = sram_read_bytes(dut, buf_id,
                                      phys_start,
                                      total_phys_rows * 16u);

    const size_t out_bytes = size_t(logical_rows) * size_t(logical_cols);
    std::vector<uint8_t> out(out_bytes, 0);

    for (int m = 0; m < logical_rows; m++) {
        for (int n = 0; n < logical_cols; n++) {
            const int phys_row = m * n_tiles + n / 16;
            const int byte_off = n % 16;
            const size_t phys_pos = size_t(phys_row) * 16u + size_t(byte_off);
            const size_t log_pos  = size_t(m) * size_t(logical_cols) + size_t(n);
            out[log_pos] = phys[phys_pos];
        }
    }
    return out;
}

// Read a flat FP16 tile (gen-2 SFU storage). Unlike the int8 SFU layout,
// golden read_fp16_tile is a plain CONTIGUOUS rows*cols*2 read from
// offset_units*16 (memory.py:read_fp16_tile), reshaped (mem_rows, mem_cols)
// and sliced [:logical_rows,:logical_cols]. Mirror that exactly (anti-drift:
// golden is the reference) and return logical_rows*logical_cols*2 little-
// endian fp16 bytes.
inline std::vector<uint8_t> sfu_read_logical_fp16(
    Vtaccel_top* dut,
    int buf_id,
    int offset_units, int mem_cols,
    int logical_rows, int logical_cols
) {
    const size_t phys_bytes =
        size_t(logical_rows) * size_t(mem_cols) * 2u;
    const auto phys = sram_read_bytes(dut, buf_id,
                                      size_t(offset_units) * 16u,
                                      phys_bytes);
    std::vector<uint8_t> out(
        size_t(logical_rows) * size_t(logical_cols) * 2u, 0);
    for (int m = 0; m < logical_rows; m++) {
        for (int n = 0; n < logical_cols; n++) {
            const size_t pp = (size_t(m) * size_t(mem_cols) + size_t(n)) * 2u;
            const size_t lp = (size_t(m) * size_t(logical_cols) + size_t(n)) * 2u;
            out[lp]     = phys[pp];
            out[lp + 1] = phys[pp + 1];
        }
    }
    return out;
}

inline std::vector<uint8_t> make_pattern(size_t size, uint8_t seed) {
    std::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i)
        data[i] = uint8_t((seed + (37 * i)) & 0xFF);
    return data;
}

inline std::vector<uint8_t> pack_i32_le(const std::vector<int32_t>& vals) {
    std::vector<uint8_t> out(vals.size() * 4);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint32_t word = uint32_t(vals[i]);
        out[i * 4 + 0] = uint8_t((word >> 0) & 0xFF);
        out[i * 4 + 1] = uint8_t((word >> 8) & 0xFF);
        out[i * 4 + 2] = uint8_t((word >> 16) & 0xFF);
        out[i * 4 + 3] = uint8_t((word >> 24) & 0xFF);
    }
    return out;
}

inline std::vector<uint8_t> pack_u16_le(const std::vector<uint16_t>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        out[i * 2 + 0] = uint8_t(vals[i] & 0xFF);
        out[i * 2 + 1] = uint8_t((vals[i] >> 8) & 0xFF);
    }
    return out;
}

inline std::vector<int32_t> unpack_i32_le(const std::vector<uint8_t>& bytes) {
    std::vector<int32_t> out(bytes.size() / 4);
    for (size_t i = 0; i < out.size(); ++i) {
        uint32_t word = uint32_t(bytes[i * 4 + 0]) |
                        (uint32_t(bytes[i * 4 + 1]) << 8) |
                        (uint32_t(bytes[i * 4 + 2]) << 16) |
                        (uint32_t(bytes[i * 4 + 3]) << 24);
        out[i] = int32_t(word);
    }
    return out;
}

} // namespace tbutil

// ============================================================================
// Test assertion macro
// ============================================================================
// Records the failure and ABORTS THE ENCLOSING (void) TEST FUNCTION, but lets
// the binary continue to the next test. It must NOT std::exit: doing so meant a
// single stale expectation silently disabled every later test in the binary
// (test_control died at 14 of 26 for ~2 months; see test_runner.h:tests_fail).
// Bumping tests_run without tests_pass makes each binary's existing
// `tests_pass != tests_run` summary check exit nonzero.
// Requires test_runner.h at the expansion site (all EXPECT users include it).
#define EXPECT(cond, msg) \
    do { \
        if (!(cond)) { \
            fprintf(stderr, "FAIL: %s  (at %s:%d)\n", msg, __FILE__, __LINE__); \
            ++tests_fail; \
            ++tests_run; \
            return; \
        } \
    } while(0)

#define PASS(name) \
    fprintf(stdout, "PASS: %s\n", name)
