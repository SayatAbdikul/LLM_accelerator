// Standalone bit-exact gate for the combinational fp32_quantize_i8.
//
// fp32_quantize_i8 produces every INT8 activation the SFU writes back, yet it
// had no bench of its own after the `_pipe` wrappers were removed. In a
// bug-injection audit, round-half-up instead of round-half-to-even
// (`ru = rb`) survived every remaining test.
//
// Oracle = host `nearbyintf` (round to nearest, ties to even) followed by a
// clamp to [-128, 127], which is the golden model's
//     np.where(np.isnan(s), 0, np.clip(np.round(s), -128, 127)).astype(int8)
// with the Option-B non-finite contract the module header documents:
//     NaN -> 0,  +Inf -> +127,  -Inf -> -128,  finite overflow -> saturate.
// The clamp is applied in float, before the integer cast, so ±Inf and huge
// values never reach an out-of-range (undefined) conversion.
//
// The oracle is checked before and while it is trusted: default rounding
// mode and tie behaviour at start-up, on every vector a second formulation
// (floor + fraction compare, the shape of the DPI helper the header names),
// and on the directed half-integer / integer vectors the result known by
// construction.
//
// Stimulus (deterministic; random bits come straight from std::mt19937):
//   1. every half-integer in [-129.5, 129.5] and its ±1-ULP neighbours
//   2. every integer in [-130, 130] and its ±1-ULP neighbours
//   3. every multiple of 1/8 in [-130, 130]
//   4. specials: NaNs, ±Inf, ±0, subnormals, huge, saturation edges
//   5. every FP32 exponent crossed with corner mantissas
//   6. EXHAUSTIVE: every float32 with 0.25 <= |x| < 256 (167,772,160 inputs).
//      Outside that range the result is trivially 0 or saturated, so this is
//      every input whose rounding can matter.
//   7. 11M random: full bit patterns, the rounding band, around half-integers,
//      and uniform over all exponents
//
// Links ONLY fp32_quantize_i8 (no taccel_top).

#include "Vfp32_quantize_i8.h"
#include "verilated.h"

#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error "test_fp32_quantize_i8 needs float expressions evaluated in binary32 (FLT_EVAL_METHOD == 0)"
#endif

static inline float    bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2bits(float f)    { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// nearbyintf (ties to even under FE_TONEAREST) + clamp + Option-B specials.
static int golden(uint32_t bits) {
  const float v = bits2f(bits);
  if (std::isnan(v)) return 0;
  float r = std::nearbyintf(v);
  if (r > 127.0f) r = 127.0f;        // also +Inf
  if (r < -128.0f) r = -128.0f;      // also -Inf
  return static_cast<int>(r);
}

// Second formulation, used for |v| < 2^20: round half to even via floor +
// fraction compare. The fraction is exact for v >= 0 and for v <= -1; for
// -1 < v < 0 it is 1 + v, which can round but never across the 0.5 decision.
static int golden_floor(float v) {
  const float fl = std::floor(v);
  const float frac = v - fl;                       // in [0, 1]
  long long q = static_cast<long long>(fl);
  if (frac > 0.5f || (frac == 0.5f && (q & 1LL))) ++q;
  if (q > 127) q = 127;
  if (q < -128) q = -128;
  return static_cast<int>(q);
}

static long g_fail = 0;
static long g_checked = 0;
static long g_oracle_fail = 0;
static long g_out_hist[256];          // result histogram, index = result + 128

static Vfp32_quantize_i8* g_dut = nullptr;

static inline void check(uint32_t bits, const char* tag) {
  const int exp = golden(bits);

  if ((bits & 0x7F800000u) < 0x49800000u) {        // |v| < 2^20 (finite)
    if (golden_floor(bits2f(bits)) != exp) {
      if (g_oracle_fail < 10)
        std::fprintf(stderr, "HOST ORACLE INCONSISTENT [%s] a=%08x nearbyintf=%d floor-form=%d\n",
                     tag, bits, exp, golden_floor(bits2f(bits)));
      ++g_oracle_fail;
    }
  }

  g_dut->a = bits;
  g_dut->eval();
  const int got = static_cast<int8_t>(g_dut->y);
  ++g_checked;
  ++g_out_hist[exp + 128];
  if (got != exp) {
    if (g_fail < 30)
      std::fprintf(stderr, "MISMATCH [%s] a=%08x (%.9g)  got=%d exp=%d\n",
                   tag, bits, static_cast<double>(bits2f(bits)), got, exp);
    ++g_fail;
  }
}

// A vector whose correct result is known by construction.
static void check_known(float v, int want_unclamped, const char* tag) {
  const int want = want_unclamped > 127 ? 127 : (want_unclamped < -128 ? -128 : want_unclamped);
  const uint32_t bits = f2bits(v);
  if (golden(bits) != want) {
    if (g_oracle_fail < 10)
      std::fprintf(stderr, "ORACLE vs construction [%s] a=%08x (%.9g) oracle=%d known=%d\n",
                   tag, bits, static_cast<double>(v), golden(bits), want);
    ++g_oracle_fail;
  }
  check(bits, tag);
}

static inline uint32_t mk(uint32_t sign, uint32_t exp_field, uint32_t mant) {
  return (sign << 31) | (exp_field << 23) | (mant & 0x7FFFFFu);
}

static bool host_fp_ok() {
  bool ok = true;
  if (std::fegetround() != FE_TONEAREST) {
    std::fprintf(stderr, "HOST: rounding mode is not FE_TONEAREST\n");
    ok = false;
  }
  struct Probe { float x; float y; };
  const Probe probes[] = {{0.5f, 0.0f}, {1.5f, 2.0f}, {2.5f, 2.0f}, {3.5f, 4.0f},
                          {-0.5f, -0.0f}, {-1.5f, -2.0f}, {-2.5f, -2.0f}, {126.5f, 126.0f},
                          {127.5f, 128.0f}, {-128.5f, -128.0f}};
  for (const Probe& pr : probes) {
    volatile float x = pr.x;
    volatile float y = std::nearbyintf(x);
    if (f2bits(y) != f2bits(pr.y)) {
      std::fprintf(stderr, "HOST: nearbyintf(%g) = %g, expected %g (ties must go to even)\n",
                   static_cast<double>(pr.x), static_cast<double>(y), static_cast<double>(pr.y));
      ok = false;
    }
  }
  return ok;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  if (!host_fp_ok()) {
    std::fprintf(stderr, "FAIL: host nearbyintf is not a valid round-half-to-even oracle\n");
    return 2;
  }
  g_dut = new Vfp32_quantize_i8;

  struct Phase { const char* name; long count; };
  std::vector<Phase> phases;
  long phase_start = 0;
  auto end_phase = [&](const char* name) {
    phases.push_back({name, g_checked - phase_start});
    phase_start = g_checked;
  };

  // ---- 1. every half-integer in [-129.5, 129.5], ±1 ULP -------------------
  long ties_to_lower = 0, ties_to_upper = 0;
  for (int k = -130; k <= 129; ++k) {
    const float h = static_cast<float>(k) + 0.5f;            // exact
    const bool k_even = (k & 1) == 0;
    check_known(std::nextafterf(h, -INFINITY), k, "half-1ulp");
    check_known(h, k_even ? k : k + 1, "half");
    check_known(std::nextafterf(h, INFINITY), k + 1, "half+1ulp");
    if (k_even) ++ties_to_lower; else ++ties_to_upper;
  }
  end_phase("half-integers, +-1 ULP");

  // ---- 2. every integer in [-130, 130], ±1 ULP ----------------------------
  for (int n = -130; n <= 130; ++n) {
    const float v = static_cast<float>(n);
    check_known(std::nextafterf(v, -INFINITY), n, "int-1ulp");
    check_known(v, n, "int");
    check_known(std::nextafterf(v, INFINITY), n, "int+1ulp");
  }
  check_known(-0.0f, 0, "int");
  end_phase("integers, +-1 ULP");

  // ---- 3. every multiple of 1/8 in [-130, 130] ----------------------------
  for (int n = -130 * 8; n <= 130 * 8; ++n)
    check(f2bits(static_cast<float>(n) * 0.125f), "eighths");
  end_phase("multiples of 1/8");

  // ---- 4. specials --------------------------------------------------------
  {
    const uint32_t D[] = {
      0x00000000u, 0x80000000u,                            // ±0
      0x7F800000u, 0xFF800000u,                            // ±Inf -> 127 / -128
      0x7FC00000u, 0xFFC00000u, 0x7F800001u, 0xFF800001u,  // NaNs -> 0
      0x7FA00000u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x7FC12345u,
      0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu,  // subnormals -> 0
      0x00400000u, 0x00800000u, 0x80800000u,
      0x7F7FFFFFu, 0xFF7FFFFFu,                            // ±FLT_MAX
      0x42FE0000u, 0x42FEFFFFu, 0x42FF0000u, 0x42FF0001u,  // 127, 127.5-, 127.5, 127.5+
      0x42FFFFFFu, 0x43000000u, 0x43000001u,               // 128-, 128, 128+
      0xC2FF0000u, 0xC2FFFFFFu, 0xC3000000u, 0xC3000001u,  // -127.5, -128+, -128, -128-
      0xC3008000u, 0xC3008001u, 0xC3007FFFu, 0xC3010000u,  // -128.5 and neighbours, -129
      0x4A800000u, 0x4A800002u, 0x4AFFFFFFu,               // 2^22 territory (1 fraction bit)
      0x4B000000u, 0x4B000001u, 0x4B7FFFFFu,               // 2^23: all integers from here
      0x4B800000u, 0xCB800000u, 0x4F000000u, 0xCF000000u,  // ±2^24, ±2^31
      0x4F800000u, 0xCF800000u, 0x5F000000u, 0xDF000000u,  // ±2^32, ±2^63
      0x5F800000u, 0xDF800000u, 0x7149F2CAu, 0xF149F2CAu,  // ±2^64, ±1e30
      0x3EFFFFFFu, 0x3F000000u, 0x3F000001u,               // 0.5-, 0.5, 0.5+
      0xBEFFFFFFu, 0xBF000000u, 0xBF000001u,
      0x3E800000u, 0x3E7FFFFFu, 0x3F7FFFFFu, 0xBF7FFFFFu,  // 0.25, 0.25-, 1-, -1+
    };
    for (uint32_t d : D) check(d, "special");
  }
  end_phase("specials");

  // ---- 5. every FP32 exponent x corner mantissas --------------------------
  {
    const uint32_t M[] = {
      0x000000u, 0x000001u, 0x7FFFFFu, 0x7FFFFEu, 0x400000u, 0x3FFFFFu, 0x400001u, 0x200000u,
      0x600000u, 0x100000u, 0x555555u, 0x2AAAAAu, 0x7F0000u, 0x7E0000u, 0x008000u, 0x010000u,
    };
    for (uint32_t e = 0; e < 256; ++e)
      for (uint32_t m : M)
        for (uint32_t s = 0; s < 2; ++s)
          check(mk(s, e, m), "exp-x-mantissa");
  }
  end_phase("all exponents x corner mantissas");

  // ---- 6. exhaustive over the whole rounding region -----------------------
  // Exponent fields 125..134 = unbiased -2..7 = 0.25 <= |x| < 256.
  for (uint32_t s = 0; s < 2; ++s)
    for (uint32_t bits = (125u << 23); bits < (135u << 23); ++bits)
      check(bits | (s << 31), "exhaustive");
  end_phase("EXHAUSTIVE 0.25 <= |x| < 256");

  // ---- 7. random ----------------------------------------------------------
  std::mt19937 rng(0x00A8B132u);
  auto r32 = [&]() -> uint32_t { return static_cast<uint32_t>(rng()); };

  for (long n = 0; n < 4000000; ++n) check(r32(), "rand-bits");
  end_phase("random: full 32-bit patterns");

  for (long n = 0; n < 3000000; ++n) {               // unbiased exponent -3..9
    const uint32_t r = r32();
    check(mk(r >> 31, 124u + ((r >> 23) & 0xFFu) % 13u, r), "rand-band");
  }
  end_phase("random: rounding band");

  for (long n = 0; n < 2000000; ++n) {               // k + 0.5 (k in -200..199), 0..3 ULP away
    const uint32_t r = r32();
    const int k = static_cast<int>(r % 400u) - 200;
    const uint32_t hb = f2bits(static_cast<float>(k) + 0.5f);
    const uint32_t delta = (r >> 16) & 3u;
    check((r & 0x80000000u) ? hb - delta : hb + delta, "rand-near-half");
  }
  end_phase("random: around half-integers");

  for (long n = 0; n < 2000000; ++n) {               // every exponent equally likely
    const uint32_t r = r32();
    check(mk(r >> 31, ((r >> 23) & 0xFFu) % 255u, r), "rand-all-exp");
  }
  end_phase("random: uniform over exponents");

  delete g_dut;

  // ---- summary ------------------------------------------------------------
  for (const Phase& ph : phases) std::printf("  %-36s %10ld\n", ph.name, ph.count);
  long min_hist = g_out_hist[0];
  for (int i = 0; i < 256; ++i) if (g_out_hist[i] < min_hist) min_hist = g_out_hist[i];
  std::printf("  every int8 result value expected at least %ld times; -128: %ld, 0: %ld, +127: %ld\n",
              min_hist, g_out_hist[0], g_out_hist[128], g_out_hist[255]);
  std::printf("  directed half-integer ties: to-even-below=%ld to-even-above=%ld\n",
              ties_to_lower, ties_to_upper);
  std::printf("fp32_quantize_i8: checked=%ld  mismatches=%ld  oracle-errors=%ld\n",
              g_checked, g_fail, g_oracle_fail);

  bool ok = (g_fail == 0) && (g_oracle_fail == 0);
  // Deterministic stimulus => exact totals; a bench that lost a phase (or ran
  // nothing) must not report PASS.
  const long EXPECTED_CHECKS = 178784061;
  if (g_checked != EXPECTED_CHECKS) {
    std::fprintf(stderr, "FAIL: ran %ld checks, expected exactly %ld\n", g_checked, EXPECTED_CHECKS);
    ok = false;
  }
  if (ties_to_lower != 130 || ties_to_upper != 130 || min_hist == 0) {
    std::fprintf(stderr, "FAIL: tie / result-value coverage collapsed\n");
    ok = false;
  }
  if (std::fegetround() != FE_TONEAREST) {
    std::fprintf(stderr, "FAIL: host rounding mode changed during the run\n");
    ok = false;
  }
  if (ok) {
    std::printf("PASS: fp32_quantize_i8 bit-exact vs nearbyintf + clamp[-128,127]\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: fp32_quantize_i8\n");
  return 1;
}
