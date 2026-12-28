// Standalone bit-exact gate for the combinational fp32_to_fp16.
//
// Every FP16 result the chip stores goes through this module, yet it had no
// bench of its own after the `_pipe` wrappers were removed.
//
// Oracle = IEEE-754 round-to-nearest-even written from its DEFINITION, not
// from the RTL's guard/sticky structure: the table of all 31,744 non-negative
// finite binary16 values is built from the value definition (exactly, in
// binary64); the result is the table entry nearest to |x|, and when x lies
// exactly half-way between two neighbours the one with the even code wins.
// The neighbour above the largest finite value (65504) is 2^16, whose code is
// the Inf code — which is exactly IEEE overflow: 65520 and above -> Inf.
//
// Non-finite contract, exactly as the module header documents it:
//     ±Inf -> ±Inf;  any NaN -> canonical qNaN 0x7E00 (sign and payload
//     dropped). NumPy / the golden model keep the sign and the top payload
//     bits (0xFFC00000 -> 0xFE00); the canonicalisation is the module's
//     documented deviation and is encoded here as documented.
//
// When the compiler has a native binary16 type every vector is additionally
// cross-checked against the float -> `_Float16` cast (bit-exact for non-NaN).
//
// Stimulus (deterministic; random bits come straight from std::mt19937):
//   1. every finite FP16 value and its ±1-ULP FP32 neighbours, both signs
//   2. EVERY FP16 rounding midpoint — all exponents, the subnormal range, the
//      underflow-to-zero tie at 2^-25 and the overflow-to-Inf tie at 65520 —
//      and its ±1-ULP FP32 neighbours, both signs. Expected codes are known by
//      construction, so the oracle itself is checked here too.
//   3. directed specials: ±0, ±Inf, NaNs, FP32 subnormals, FLT_MAX, ...
//   4. every FP32 exponent crossed with corner mantissas
//   5. 11M random: full bit patterns, the FP16-relevant exponent band, and
//      tie-heavy patterns for the normal and the subnormal result ranges
//
// Links ONLY fp32_to_fp16 (no taccel_top).

#include "Vfp32_to_fp16.h"
#include "verilated.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static inline float    bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2bits(float f)    { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static const uint16_t QNAN16   = 0x7E00u;
static const int      INF_CODE = 0x7C00;

// HV[c] = value of the non-negative binary16 code c (0..0x7BFF). HV[0x7C00] is
// 2^16: the next point of the (unbounded-exponent) binary16 grid above 65504.
static double HV[INF_CODE + 1];

static void build_table() {
  for (int c = 0; c < INF_CODE; ++c) {
    const int e = c >> 10, m = c & 0x3FF;
    HV[c] = (e == 0) ? std::ldexp(static_cast<double>(m), -24)
                     : std::ldexp(static_cast<double>(1024 + m), e - 25);
  }
  HV[INF_CODE] = 65536.0;
}

// IEEE-754 binary32 -> binary16, round to nearest, ties to even.
static uint16_t ref_fp32_to_fp16(uint32_t bits) {
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const float f = bits2f(bits);
  if (std::isnan(f)) return QNAN16;
  const double mag = std::fabs(static_cast<double>(f));
  if (mag >= HV[INF_CODE]) return sign | static_cast<uint16_t>(INF_CODE);
  // Largest code lo with HV[lo] <= mag (HV is strictly increasing).
  int lo = 0, hi = INF_CODE;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (HV[mid] <= mag) lo = mid; else hi = mid;
  }
  // The half-way point of two neighbouring binary16 values has at most 12
  // significant bits: exact in binary64.
  const double half = 0.5 * (HV[lo] + HV[hi]);
  int code;
  if (mag < half) code = lo;
  else if (mag > half) code = hi;
  else code = (lo & 1) ? hi : lo;                 // tie -> even code
  return sign | static_cast<uint16_t>(code);
}

static long g_fail = 0;
static long g_checked = 0;
static long g_oracle_fail = 0;
static long g_native_checked = 0;
static long g_res_zero = 0, g_res_sub = 0, g_res_norm = 0, g_res_inf = 0, g_res_nan = 0;

static Vfp32_to_fp16* g_dut = nullptr;

static void check(uint32_t bits, const char* tag) {
  const uint16_t exp = ref_fp32_to_fp16(bits);

#if defined(__FLT16_MANT_DIG__)
  {
    const _Float16 hv = static_cast<_Float16>(bits2f(bits));
    uint16_t nb;
    std::memcpy(&nb, &hv, sizeof(nb));
    const bool nan_in = (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0;
    const bool native_ok = nan_in ? ((nb & 0x7C00u) == 0x7C00u && (nb & 0x03FFu) != 0)
                                  : (nb == exp);
    ++g_native_checked;
    if (!native_ok) {
      if (g_oracle_fail < 10)
        std::fprintf(stderr, "ORACLE vs _Float16 [%s] a=%08x ref=%04x native=%04x\n",
                     tag, bits, exp, nb);
      ++g_oracle_fail;
    }
  }
#endif

  const uint32_t ee = (exp >> 10) & 0x1Fu, em = exp & 0x3FFu;
  if (ee == 0) { if (em == 0) ++g_res_zero; else ++g_res_sub; }
  else if (ee == 31) { if (em == 0) ++g_res_inf; else ++g_res_nan; }
  else ++g_res_norm;

  g_dut->a = bits;
  g_dut->eval();
  const uint16_t got = g_dut->y;
  ++g_checked;
  if (got != exp) {
    if (g_fail < 30)
      std::fprintf(stderr, "MISMATCH [%s] a=%08x (%.9g)  got=%04x exp=%04x\n",
                   tag, bits, static_cast<double>(bits2f(bits)), got, exp);
    ++g_fail;
  }
}

// A vector whose correct result is known by construction: checks the oracle
// against that knowledge as well as the DUT against the oracle.
static void check_known(uint32_t mag_bits, int code, const char* tag) {
  for (uint32_t s = 0; s < 2; ++s) {
    const uint32_t bits = mag_bits | (s << 31);
    const uint16_t want = static_cast<uint16_t>(code) | static_cast<uint16_t>(s << 15);
    if (ref_fp32_to_fp16(bits) != want) {
      if (g_oracle_fail < 10)
        std::fprintf(stderr, "ORACLE vs construction [%s] a=%08x ref=%04x known=%04x\n",
                     tag, bits, ref_fp32_to_fp16(bits), want);
      ++g_oracle_fail;
    }
    check(bits, tag);
  }
}

// binary32 bit pattern of a value that must be exactly representable.
static uint32_t exact_bits(double v) {
  const float f = static_cast<float>(v);
  if (static_cast<double>(f) != v) ++g_oracle_fail;
  return f2bits(f);
}

static inline uint32_t mk(uint32_t sign, uint32_t exp_field, uint32_t mant) {
  return (sign << 31) | (exp_field << 23) | (mant & 0x7FFFFFu);
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  build_table();
  g_dut = new Vfp32_to_fp16;

  struct Phase { const char* name; long count; };
  std::vector<Phase> phases;
  long phase_start = 0;
  auto end_phase = [&](const char* name) {
    phases.push_back({name, g_checked - phase_start});
    phase_start = g_checked;
  };

  // ---- 1. every finite FP16 value and its ±1-ULP FP32 neighbours ----------
  for (int c = 0; c < INF_CODE; ++c) {
    const uint32_t vb = exact_bits(HV[c]);
    if (c > 0) check_known(vb - 1u, c, "value-1ulp");
    check_known(vb, c, "value");
    check_known(vb + 1u, c, "value+1ulp");
  }
  end_phase("every FP16 value, +-1 ULP");

  // ---- 2. every FP16 rounding midpoint and its ±1-ULP FP32 neighbours -----
  long ties_down = 0, ties_up = 0;
  for (int c = 0; c < INF_CODE; ++c) {
    const uint32_t mb = exact_bits(0.5 * (HV[c] + HV[c + 1]));
    const bool up = (c & 1) != 0;                // odd code below -> even code above
    check_known(mb - 1u, c, "midpoint-1ulp");
    check_known(mb, up ? c + 1 : c, "midpoint");
    check_known(mb + 1u, c + 1, "midpoint+1ulp");
    if (up) ++ties_up; else ++ties_down;
  }
  end_phase("every FP16 midpoint, +-1 ULP");

  // ---- 3. directed specials -----------------------------------------------
  {
    const uint32_t D[] = {
      0x00000000u, 0x80000000u,                           // ±0
      0x7F800000u, 0xFF800000u,                           // ±Inf
      0x7FC00000u, 0xFFC00000u, 0x7F800001u, 0xFF800001u, // q/sNaN, both signs
      0x7FA00000u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x7FC12345u, 0x7F801000u, 0x7F802000u,
      0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu, // FP32 subnormals -> ±0
      0x00400000u, 0x00800000u, 0x80800000u, 0x00800001u, // around min normal -> ±0
      0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F000000u,              // ±FLT_MAX -> ±Inf
      0x477FE000u,                                        // 65504 = FP16 max
      0x477FEFFFu, 0x477FF000u, 0x477FF001u,              // 65520 tie -> Inf
      0x477FFFFFu, 0x47800000u, 0x47800001u,              // 2^16 and neighbours
      0x38800000u, 0x387FFFFFu, 0x38800001u,              // 2^-14: normal/subnormal edge
      0x387FE000u, 0x387FF000u, 0x387FF001u, 0x387FEFFFu, // max subnormal and the tie above it
      0x33800000u, 0x337FFFFFu, 0x33800001u,              // 2^-24 = min FP16 subnormal
      0x33000000u, 0x32FFFFFFu, 0x33000001u,              // 2^-25: tie to zero
      0x33400000u, 0x33C00000u,                           // 1.5 * 2^-25, 1.5 * 2^-24 (tie -> 2)
      0x32800000u, 0x32000000u,                           // 2^-26, 2^-27 -> 0
      0x3F800000u, 0xBF800000u, 0x3F7FFFFFu, 0x3F800001u, // ±1 and neighbours
      0x3F801000u, 0x3F803000u,                           // 1 + 1/2 ULP16 (down), 1 + 3/2 ULP16 (up)
      0x40490FDBu, 0x3EAAAAABu, 0x412DE000u,              // pi, 1/3, 10.8671875
    };
    for (uint32_t d : D) check(d, "directed");
  }
  end_phase("directed specials");

  // ---- 4. every FP32 exponent x corner mantissas --------------------------
  {
    const uint32_t M[] = {
      0x000000u, 0x000001u, 0x000FFFu, 0x001000u, 0x001001u, 0x001FFFu, 0x002000u, 0x003000u,
      0x7FE000u, 0x7FEFFFu, 0x7FF000u, 0x7FF001u, 0x7FFFFFu, 0x400000u, 0x3FFFFFu, 0x400001u,
      0x555555u, 0x2AAAAAu, 0x000800u, 0x7FF800u, 0x100000u, 0x200000u, 0x600000u, 0x7FFFFEu,
    };
    for (uint32_t e = 0; e < 256; ++e)
      for (uint32_t m : M)
        for (uint32_t s = 0; s < 2; ++s)
          check(mk(s, e, m), "exp-x-mantissa");
  }
  end_phase("all exponents x corner mantissas");

  // ---- 5. random ----------------------------------------------------------
  std::mt19937 rng(0x132F1632u);
  auto r32 = [&]() -> uint32_t { return static_cast<uint32_t>(rng()); };

  for (long n = 0; n < 4000000; ++n) check(r32(), "rand-bits");
  end_phase("random: full 32-bit patterns");

  // Unbiased exponent in [-30, 19]: everything from "rounds to zero" through
  // the subnormal and normal FP16 ranges to "overflows to Inf".
  for (long n = 0; n < 3000000; ++n) {
    const uint32_t r = r32();
    check(mk(r >> 31, 97u + ((r >> 23) & 0xFFu) % 50u, r), "rand-fp16-band");
  }
  end_phase("random: FP16 exponent band");

  // Normal FP16 results (E in [-14, 15]) with the 13 dropped bits forced onto
  // and right next to the half-way pattern.
  for (long n = 0; n < 2000000; ++n) {
    const uint32_t r = r32(), q = r32();
    uint32_t low;
    switch (q & 7u) {
      case 0:  low = 0x1000u; break;                              // exact tie
      case 1:  low = 0x0FFFu; break;                              // just below
      case 2:  low = 0x1001u; break;                              // just above
      case 3:  low = 0x1000u | (1u << ((q >> 3) % 12u)); break;   // tie + one sticky bit
      case 4:  low = 0x0000u; break;                              // exact
      case 5:  low = 0x1FFFu; break;
      default: low = (q >> 3) & 0x1FFFu; break;
    }
    check(mk(r >> 31, 113u + ((r >> 23) & 0xFFu) % 30u, (r & 0x7FE000u) | low), "rand-tie-normal");
  }
  end_phase("random: tie-heavy, normal result");

  // Subnormal FP16 results (E in [-25, -15]): the rounding position moves
  // with the exponent; force the bits below it onto / next to half-way.
  for (long n = 0; n < 2000000; ++n) {
    const uint32_t r = r32(), q = r32();
    const int E = -25 + static_cast<int>(((r >> 23) & 0xFFu) % 11u);   // -25 .. -15
    const int shamt = -E - 1;                                         // 14 .. 24
    const uint32_t halfbit = 1u << (shamt - 1);
    const uint32_t keep_mask = ~((1u << shamt) - 1u);                 // shamt <= 24
    uint32_t low;
    switch (q & 7u) {
      case 0:  low = halfbit; break;
      case 1:  low = halfbit - 1u; break;
      case 2:  low = halfbit + 1u; break;
      case 3:  low = halfbit | (1u << ((q >> 3) % static_cast<uint32_t>(shamt - 1))); break;
      case 4:  low = 0u; break;
      default: low = (q >> 3) & ~keep_mask; break;
    }
    const uint32_t sig = ((r | 0x800000u) & keep_mask & 0xFFFFFFu) | low;
    check(mk(r >> 31, static_cast<uint32_t>(E + 127), sig), "rand-tie-subnormal");
  }
  end_phase("random: tie-heavy, subnormal result");

  delete g_dut;

  // ---- summary ------------------------------------------------------------
  for (const Phase& ph : phases) std::printf("  %-36s %10ld\n", ph.name, ph.count);
  std::printf("  result classes: zero=%ld subnormal=%ld normal=%ld inf=%ld nan=%ld\n",
              g_res_zero, g_res_sub, g_res_norm, g_res_inf, g_res_nan);
  std::printf("  FP16 midpoints (exact ties), per sign: to-even-below=%ld to-even-above=%ld\n",
              ties_down, ties_up);
#if defined(__FLT16_MANT_DIG__)
  std::printf("  oracle cross-check vs native _Float16: checked=%ld\n", g_native_checked);
#else
  std::printf("  oracle cross-check vs native _Float16: SKIPPED (no _Float16 on this compiler)\n");
#endif
  std::printf("fp32_to_fp16: checked=%ld  mismatches=%ld  oracle-errors=%ld\n",
              g_checked, g_fail, g_oracle_fail);

  bool ok = (g_fail == 0) && (g_oracle_fail == 0);
  // Deterministic stimulus => exact totals; a bench that lost a phase (or ran
  // nothing) must not report PASS.
  const long EXPECTED_CHECKS = 11393272;
  if (g_checked != EXPECTED_CHECKS) {
    std::fprintf(stderr, "FAIL: ran %ld checks, expected exactly %ld\n", g_checked, EXPECTED_CHECKS);
    ok = false;
  }
  if (ties_down != 15872 || ties_up != 15872) {
    std::fprintf(stderr, "FAIL: midpoint coverage is not all 31744 FP16 midpoints\n");
    ok = false;
  }
#if defined(__FLT16_MANT_DIG__)
  if (g_native_checked != g_checked) ok = false;
#endif
  if (ok) {
    std::printf("PASS: fp32_to_fp16 bit-exact vs IEEE-754 round-to-nearest-even reference\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: fp32_to_fp16\n");
  return 1;
}
