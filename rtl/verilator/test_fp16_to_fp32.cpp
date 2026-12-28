// Standalone EXHAUSTIVE bit-exact gate for the combinational fp16_to_fp32.
//
// binary16 has only 65,536 bit patterns, so every one of them is checked.
//
// Oracle = a conversion written from the IEEE-754 binary16 VALUE definition
// (not from the RTL's leading-one search / shift structure):
//     normal     (-1)^s * 2^(e-15) * (1 + m/2^10)        e in 1..30
//     subnormal  (-1)^s * 2^-14    * (m/2^10)            e == 0
// evaluated exactly in binary64 with ldexp and narrowed to binary32. Every
// binary16 value is exactly representable in binary32, so the narrowing is
// exact — and the bench asserts that it was.
//
// Non-finite contract, exactly as the module header documents it:
//     ±Inf -> ±Inf;  any NaN -> canonical qNaN 0x7FC00000 (sign and payload
//     dropped). NumPy / the golden model keep the sign and payload
//     (0xFE00 -> 0xFFC00000); the canonicalisation is the module's documented
//     deviation and is encoded here as documented.
//
// When the compiler has a native binary16 type the oracle is additionally
// cross-checked against the `_Float16` -> float cast on all 65,536 inputs
// (bit-exact for non-NaN; NaN must stay NaN).
//
// Links ONLY fp16_to_fp32 (no taccel_top).

#include "Vfp16_to_fp32.h"
#include "verilated.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static inline uint32_t f2bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static const uint32_t QNAN32 = 0x7FC00000u;

static long g_oracle_fail = 0;

// IEEE-754 binary16 -> binary32, from the value definition.
static uint32_t ref_fp16_to_fp32(uint16_t h) {
  const uint32_t s = (h >> 15) & 1u;
  const int      e = (h >> 10) & 0x1F;
  const int      m = h & 0x3FF;
  if (e == 31) return m ? QNAN32 : ((s << 31) | 0x7F800000u);
  // (1024 + m) * 2^(e - 25) == 2^(e-15) * (1 + m/1024);  m * 2^-24 == 2^-14 * m/1024
  const double mag = (e == 0) ? std::ldexp(static_cast<double>(m), -24)
                              : std::ldexp(static_cast<double>(1024 + m), e - 25);
  const float f = static_cast<float>(mag);
  if (static_cast<double>(f) != mag) ++g_oracle_fail;   // must be exact
  return f2bits(f) | (s << 31);
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Vfp16_to_fp32* dut = new Vfp16_to_fp32;

  long checked = 0, fail = 0;
  long n_zero = 0, n_sub = 0, n_norm = 0, n_inf = 0, n_nan = 0;
  long native_checked = 0, native_fail = 0;
  uint32_t prev_pos = 0;
  long order_fail = 0;

  for (uint32_t bits = 0; bits < 0x10000u; ++bits) {
    const uint16_t h = static_cast<uint16_t>(bits);
    const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    const uint32_t exp = ref_fp16_to_fp32(h);

    if (e == 0) { if (m == 0) ++n_zero; else ++n_sub; }
    else if (e == 31) { if (m == 0) ++n_inf; else ++n_nan; }
    else ++n_norm;

    // Oracle sanity independent of the formula: over the positive non-NaN
    // codes the binary32 result must be strictly increasing (so is its bit
    // pattern), i.e. the conversion preserves order.
    if (h <= 0x7C00u) {
      if (h != 0 && exp <= prev_pos) ++order_fail;
      prev_pos = exp;
    }

#if defined(__FLT16_MANT_DIG__)
    {
      _Float16 hv;
      std::memcpy(&hv, &h, sizeof(hv));
      const float nf = static_cast<float>(hv);
      const bool is_nan_in = (e == 31) && (m != 0);
      ++native_checked;
      if (is_nan_in ? !std::isnan(nf) : (f2bits(nf) != exp)) {
        if (native_fail < 10)
          std::fprintf(stderr, "ORACLE vs _Float16: h=%04x ref=%08x native=%08x\n",
                       h, exp, f2bits(nf));
        ++native_fail;
      }
    }
#endif

    dut->a = h;
    dut->eval();
    const uint32_t got = dut->y;
    ++checked;
    if (got != exp) {
      if (fail < 30)
        std::fprintf(stderr, "MISMATCH h=%04x got=%08x exp=%08x\n", h, got, exp);
      ++fail;
    }
  }
  delete dut;

  std::printf("  classes: zero=%ld subnormal=%ld normal=%ld inf=%ld nan=%ld\n",
              n_zero, n_sub, n_norm, n_inf, n_nan);
#if defined(__FLT16_MANT_DIG__)
  std::printf("  oracle cross-check vs native _Float16: checked=%ld mismatches=%ld\n",
              native_checked, native_fail);
#else
  std::printf("  oracle cross-check vs native _Float16: SKIPPED (no _Float16 on this compiler)\n");
#endif
  std::printf("fp16_to_fp32: checked=%ld  mismatches=%ld  oracle-errors=%ld\n",
              checked, fail, g_oracle_fail + native_fail + order_fail);

  bool ok = (fail == 0) && (g_oracle_fail == 0) && (native_fail == 0) && (order_fail == 0);
  if (checked != 65536 || n_zero != 2 || n_sub != 2046 || n_norm != 61440 ||
      n_inf != 2 || n_nan != 2046) {
    std::fprintf(stderr, "FAIL: not exhaustive (checked=%ld)\n", checked);
    ok = false;
  }
#if defined(__FLT16_MANT_DIG__)
  if (native_checked != 65536) ok = false;
#endif
  if (ok) {
    std::printf("PASS: fp16_to_fp32 EXHAUSTIVE (65536/65536) bit-exact\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: fp16_to_fp32\n");
  return 1;
}
