// Standalone bit-exact gate for the combinational fp32_mul.
//
// fp32_mul is instantiated all over the SFU (and inside fp32_exp / fp32_gelu),
// but had no bench of its own after the `_pipe` wrappers were removed. In a
// bug-injection audit a dropped tie-to-even (`ru = g & st`) survived every
// remaining test, because a random pair hits an exact rounding tie only about
// once in 2^23 tries. This bench therefore CONSTRUCTS the ties.
//
// Oracle = the host's IEEE-754 binary32 multiply (round-to-nearest-even), with
// the module's documented non-finite contract (fp32_mul.sv header): every NaN
// result — a NaN operand or inf*0 — is the canonical qNaN 0x7FC00000. NumPy
// (the golden model) and x86 keep sign/payload there (inf*0 = 0xFFC00000);
// the canonicalisation is the module's documented deviation, so it is encoded
// here exactly as documented. Everything else must match bit for bit.
//
// The host oracle is itself checked before it is trusted: default rounding
// mode, no flush-to-zero / denormals-are-zero, correct tie handling, and on
// every vector the float product is compared with the exactly-computed double
// product rounded once to float (two different host code paths).
//
// Stimulus (all deterministic; random bits come straight from std::mt19937):
//   1. special-value cross matrix: ±0, ±Inf, NaNs, ±min/max subnormal, ±min
//      normal, ±max finite, ±1, ... and EVERY power of two 2^-149..2^127
//   2. constructed exact rounding ties with a normal result, both directions
//   3. constructed exact rounding ties with a subnormal result (the 2^-150
//      step), incl. the tie that carries into the smallest normal
//   4. overflow boundary (results around 2^128, incl. the tie at
//      FLT_MAX + 1/2 ULP and non-power-of-two overflows)
//   5. underflow / subnormal-result boundary (results around 2^-126..2^-151)
//   6. 11M random pairs: full bit patterns, finite normals, a subnormal-heavy
//      distribution and an exponent-near-the-limits distribution
//
// Links ONLY fp32_mul (no taccel_top).

#include "Vfp32_mul.h"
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
#error "test_fp32_mul needs float expressions evaluated in binary32 (FLT_EVAL_METHOD == 0)"
#endif

#if defined(__GNUC__) || defined(__clang__)
#define TB_NOINLINE __attribute__((noinline))
#else
#define TB_NOINLINE
#endif

static inline float    bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2bits(float f)    { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static const uint32_t QNAN = 0x7FC00000u;

enum Kind { K_NAN = 0, K_OVERFLOW, K_EXACT, K_INEXACT, K_TIE_UP, K_TIE_DOWN, K_COUNT };
static const char* const KIND_NAME[K_COUNT] = {
  "NaN result", "overflow to Inf", "exact", "inexact (not a tie)",
  "tie -> larger magnitude", "tie -> smaller magnitude",
};

static long g_fail = 0;
static long g_checked = 0;
static long g_oracle_fail = 0;      // host float vs host exact-double disagreement
static long g_construct_fail = 0;   // a constructed tie was not the tie it claims to be
static long g_kind[K_COUNT] = {0, 0, 0, 0, 0, 0};
static long g_subnormal_results = 0;

// The exact real product. A 24x24-bit significand product needs 48 bits and
// the exponent stays far inside binary64's range, so this is exact. Kept out
// of line so the compiler cannot narrow it back into a float multiply.
TB_NOINLINE static double exact_product(float a, float b) {
  return static_cast<double>(a) * static_cast<double>(b);
}

// Classify how the host rounded this product (statistics + the proof that the
// constructed ties really are ties). `r` is the host float product.
static Kind classify(float fa, float fb, float r, double p) {
  if (std::isnan(r)) return K_NAN;
  if (std::isinf(r)) return (std::isinf(fa) || std::isinf(fb)) ? K_EXACT : K_OVERFLOW;
  const double rd = static_cast<double>(r);
  if (rd == p) return K_EXACT;
  // r is one of the two floats bracketing p; `o` is the other one.
  const bool away = std::fabs(rd) > std::fabs(p);
  const float toward = away ? 0.0f : (std::signbit(r) ? -INFINITY : INFINITY);
  const double od = static_cast<double>(std::nextafterf(r, toward));
  // rd - p and od - p are exact in binary64 (integer multiples of p's LSB).
  if (std::fabs(rd - p) == std::fabs(od - p)) return away ? K_TIE_UP : K_TIE_DOWN;
  return K_INEXACT;
}

static Kind check(Vfp32_mul* dut, uint32_t au, uint32_t bu, const char* tag) {
  dut->a = au;
  dut->b = bu;
  dut->eval();
  const uint32_t got = dut->y;

  const float fa = bits2f(au), fb = bits2f(bu);
  const float r = fa * fb;                                  // the oracle
  const uint32_t exp = std::isnan(r) ? QNAN : f2bits(r);

  // Host self-check: exact product in double, rounded ONCE to float.
  const double p = exact_product(fa, fb);
  const float r2 = static_cast<float>(p);
  if (!(std::isnan(r) && std::isnan(r2)) && f2bits(r) != f2bits(r2)) {
    if (g_oracle_fail < 10)
      std::fprintf(stderr, "HOST ORACLE INCONSISTENT [%s] a=%08x b=%08x float=%08x via-double=%08x\n",
                   tag, au, bu, f2bits(r), f2bits(r2));
    ++g_oracle_fail;
  }

  const Kind k = classify(fa, fb, r, p);
  ++g_kind[k];
  if (!std::isnan(r) && (exp & 0x7F800000u) == 0 && (exp & 0x007FFFFFu) != 0) ++g_subnormal_results;

  ++g_checked;
  if (got != exp) {
    if (g_fail < 30)
      std::fprintf(stderr,
                   "MISMATCH [%s] a=%08x b=%08x  got=%08x exp=%08x  (%.9g * %.9g, %s)\n",
                   tag, au, bu, got, exp, static_cast<double>(fa), static_cast<double>(fb),
                   KIND_NAME[k]);
    ++g_fail;
  }
  return k;
}

static inline uint32_t mk(uint32_t sign, uint32_t exp_field, uint32_t mant) {
  return (sign << 31) | (exp_field << 23) | (mant & 0x7FFFFFu);
}

static inline int bitlen(uint64_t v) { int n = 0; while (v) { ++n; v >>= 1; } return n; }

// A NORMAL float whose value is A * 2^(e - 126 - n) for an odd A with exactly
// n significant bits (1 <= n <= 24) and biased exponent field e (1..254).
static inline uint32_t enc_odd(uint32_t sign, uint32_t A, int n, int e) {
  return mk(sign, static_cast<uint32_t>(e), A << (24 - n));
}

// Refuse to run on a host whose float arithmetic is not the oracle we claim.
static bool host_fp_ok() {
  bool ok = true;
  if (std::fegetround() != FE_TONEAREST) {
    std::fprintf(stderr, "HOST: rounding mode is not FE_TONEAREST\n");
    ok = false;
  }
  struct Probe { uint32_t a, b, y; const char* what; };
  const Probe probes[] = {
    {0x00800000u, 0x3F000000u, 0x00400000u, "min normal * 0.5 must be subnormal (flush-to-zero on?)"},
    {0x00000001u, 0x40000000u, 0x00000002u, "subnormal operand (denormals-are-zero on?)"},
    {0x3FC00000u, 0x3F800001u, 0x3FC00002u, "tie 1.5*(1+ulp) must round up to even"},
    {0x3FC00000u, 0x3F800003u, 0x3FC00004u, "tie 1.5*(1+3ulp) must round down to even"},
    {0x00000001u, 0x3F000000u, 0x00000000u, "2^-150 tie must round to zero"},
    {0x7F7FFFFFu, 0x40000000u, 0x7F800000u, "FLT_MAX * 2 must overflow to +Inf"},
  };
  for (const Probe& pr : probes) {
    volatile float a = bits2f(pr.a);
    volatile float b = bits2f(pr.b);
    volatile float y = a * b;
    if (f2bits(y) != pr.y) {
      std::fprintf(stderr, "HOST: %s: %08x * %08x = %08x, expected %08x\n",
                   pr.what, pr.a, pr.b, f2bits(y), pr.y);
      ok = false;
    }
  }
  return ok;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  if (!host_fp_ok()) {
    std::fprintf(stderr, "FAIL: host float arithmetic is not a valid IEEE-754 RNE oracle\n");
    return 2;
  }
  Vfp32_mul* dut = new Vfp32_mul;

  struct Phase { const char* name; long count; };
  std::vector<Phase> phases;
  long phase_start = 0;
  auto end_phase = [&](const char* name) {
    phases.push_back({name, g_checked - phase_start});
    phase_start = g_checked;
  };

  // ---- 1. special-value cross matrix --------------------------------------
  std::vector<uint32_t> V = {
    0x00000000u, 0x80000000u,                            // ±0
    0x7F800000u, 0xFF800000u,                            // ±Inf
    0x7FC00000u, 0xFFC00000u,                            // ±qNaN
    0x7F800001u, 0xFF800001u,                            // ±sNaN (smallest payload)
    0x7FA00000u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x7FC12345u,  // other NaN payloads
    0x00000001u, 0x80000001u,                            // ±min subnormal
    0x007FFFFFu, 0x807FFFFFu,                            // ±max subnormal
    0x00400000u, 0x00000003u, 0x00555555u,               // more subnormals
    0x00800000u, 0x80800000u,                            // ±min normal
    0x00800001u, 0x00FFFFFFu,
    0x7F7FFFFFu, 0xFF7FFFFFu,                            // ±max finite
    0x7F7FFFFEu, 0x7F000000u, 0x7F000001u,
    0x3F800000u, 0xBF800000u,                            // ±1
    0x3F7FFFFFu, 0x3F800001u, 0xBF7FFFFFu, 0xBF800001u,  // ±(1 -/+ ulp)
    0x3FC00000u, 0x3FB504F3u, 0x3FB504F4u,               // 1.5, sqrt(2) both sides
    0x3FFFFFFFu, 0x40490FDBu, 0x402DF854u,               // 2-ulp, pi, e
    0x4B000000u, 0x4B000001u, 0x4B800000u, 0x4B7FFFFFu,  // 2^23, 2^24 territory
    0x34000000u, 0x33800000u, 0x33000000u,               // 2^-23, 2^-24, 2^-25
    0x749DC5AEu, 0x0DA24260u, 0x20000000u, 0x60000000u,  // 1e32, 1e-30, 2^-63, 2^65
  };
  // Every power of two, both signs: 2^-149 .. 2^127.
  for (int k = -149; k <= 127; ++k) {
    const uint32_t bits = (k < -126) ? (1u << (k + 149))
                                     : (static_cast<uint32_t>(k + 127) << 23);
    V.push_back(bits);
    V.push_back(bits | 0x80000000u);
  }
  for (uint32_t a : V)
    for (uint32_t b : V)
      check(dut, a, b, "special-cross");
  end_phase("special-value cross matrix");

  std::mt19937 rng(0x0F32A111u);
  auto r32 = [&]() -> uint32_t { return static_cast<uint32_t>(rng()); };
  // Odd integer with exactly n significant bits (1 <= n <= 24).
  auto odd_n = [&](int n) -> uint32_t {
    if (n == 1) return 1u;
    return (r32() & ((1u << n) - 1u)) | 1u | (1u << (n - 1));
  };

  // ---- 2. constructed exact ties, NORMAL result ---------------------------
  // a = A*2^i, b = B*2^j with A, B odd and N = A*B exactly 25 bits long. The
  // product keeps N's top 24 bits; the single dropped bit is N's LSB = 1 and
  // nothing lies below it: an exact tie. Bit 1 of N (the kept LSB) decides
  // whether round-half-to-even goes up or down.
  long ties_up = 0, ties_down = 0, ties_overflow = 0;
  auto constructed = [&](uint32_t a, uint32_t b, uint64_t N, const char* tag) {
    const Kind k = check(dut, a, b, tag);
    const bool expect_up = ((N >> 1) & 1u) != 0;
    if (k == K_OVERFLOW) { ++ties_overflow; return; }   // the tie at FLT_MAX + 1/2 ULP
    if (k != (expect_up ? K_TIE_UP : K_TIE_DOWN)) {
      if (g_construct_fail < 10)
        std::fprintf(stderr, "CONSTRUCTION ERROR [%s] a=%08x b=%08x N=%llx is '%s', wanted a tie %s\n",
                     tag, a, b, static_cast<unsigned long long>(N), KIND_NAME[k],
                     expect_up ? "up" : "down");
      ++g_construct_fail;
      return;
    }
    if (expect_up) ++ties_up; else ++ties_down;
  };
  for (long n = 0; n < 500000; ++n) {
    int na, nb;
    uint32_t A = 0, B = 0;
    uint64_t N;
    do {
      na = 2 + static_cast<int>(r32() % 23u);                  // 2..24
      nb = 25 - na + static_cast<int>(r32() & 1u);             // 25-na or 26-na
      if (nb < 1 || nb > 24) { N = 0; continue; }
      A = odd_n(na);
      B = odd_n(nb);
      N = static_cast<uint64_t>(A) * B;
    } while (bitlen(N) != 25);
    // Result exponent e_r = ea + eb - 228 - na - nb must stay in [-126, 127].
    const int ea = 1 + static_cast<int>(r32() % 254u);
    int lo = 102 + na + nb - ea, hi = 355 + na + nb - ea;
    if (lo < 1) lo = 1;
    if (hi > 254) hi = 254;
    const int eb = lo + static_cast<int>(r32() % static_cast<uint32_t>(hi - lo + 1));
    const uint32_t s = r32();
    constructed(enc_odd(s & 1u, A, na, ea), enc_odd((s >> 1) & 1u, B, nb, eb), N, "tie-normal");
  }
  end_phase("constructed ties, normal result");

  // ---- 3. constructed exact ties, SUBNORMAL result ------------------------
  // The exact product is N * 2^-150 with N odd: exactly half-way between two
  // multiples of the 2^-149 subnormal step (N < 2^24), or a one-bit tie in the
  // lowest normal binade (2^24 <= N < 2^25).
  // `sel`: bit 0 = use a subnormal operand (when A fits), bits 27:1 = which
  // exponent split, bits 29:28 = the two operand signs.
  auto sub_tie = [&](uint32_t A, uint32_t B, uint32_t sel, const char* tag) {
    const int na = bitlen(A), nb = bitlen(B);
    const uint64_t N = static_cast<uint64_t>(A) * B;
    uint32_t a, b;
    if ((sel & 1u) && na <= 23) {
      a = A;                                   // subnormal operand: A * 2^-149
      b = enc_odd(0, B, nb, 125 + nb);         // B * 2^-1
    } else {
      // Two normals with ea + eb = 102 + na + nb  =>  product = N * 2^-150.
      const int sum = 102 + na + nb;
      const int ea = 1 + static_cast<int>(((sel >> 1) & 0x7FFFFFFu) % static_cast<uint32_t>(sum - 1));
      a = enc_odd(0, A, na, ea);
      b = enc_odd(0, B, nb, sum - ea);
    }
    a |= ((sel >> 28) & 1u) << 31;
    b |= ((sel >> 29) & 1u) << 31;
    constructed(a, b, N, tag);
    constructed(b, a, N, tag);
  };
  // Directed: the smallest ties and the tie that carries into the min normal.
  const uint32_t tie_directed[][2] = {
    {1u, 1u},                       // 2^-150 exactly     -> 0
    {3u, 1u}, {1u, 3u},             // 1.5 steps          -> 2
    {5u, 1u}, {7u, 1u}, {3u, 3u}, {5u, 3u},
    {0x7FFFFFu, 1u},                // (2^23-1)/2 steps
    {0xFFFFFFu, 1u},                // (2^24-1)/2 steps   -> min normal (carry)
    {0xFFFFFDu, 1u},                // the tie just below -> rounds down
    {4095u, 4097u},                 // 2^24 - 1 again, from two factors
    {4097u, 4097u},                 // 25-bit N: one-bit tie in the lowest normal binade
  };
  for (const auto& t : tie_directed)
    for (uint32_t form = 0; form < 2; ++form)
      for (uint32_t k = 0; k < 32; ++k)
        for (uint32_t signs = 0; signs < 4; ++signs)
          sub_tie(t[0], t[1], form | ((k * 4u + 1u) << 1) | (signs << 28), "tie-subnormal-directed");
  for (long n = 0; n < 250000; ++n) {
    const int na = 1 + static_cast<int>(r32() % 24u);                             // 1..24
    const int nb = 1 + static_cast<int>(r32() % static_cast<uint32_t>(25 - na));  // na+nb <= 25
    const uint32_t A = odd_n(na), B = odd_n(nb);
    sub_tie(A, B, r32(), "tie-subnormal");
  }
  end_phase("constructed ties, subnormal result");

  // Mantissa patterns that sit on carry / rounding corners.
  const uint32_t M[] = {
    0x000000u, 0x000001u, 0x000002u, 0x7FFFFFu, 0x7FFFFEu, 0x400000u, 0x3FFFFFu, 0x400001u,
    0x3504F3u, 0x3504F4u, 0x555555u, 0x2AAAAAu, 0x7FF000u, 0x000FFFu, 0x100000u, 0x600000u,
  };
  const int NM = sizeof(M) / sizeof(M[0]);

  // ---- 4. overflow boundary -----------------------------------------------
  {
    // The exact tie at FLT_MAX + 1/2 ULP: N = 2^25 - 1 = 31 * 601 * 1801 at 2^103.
    const uint32_t f[][2] = {{31u, 1082401u}, {601u, 55831u}, {1801u, 18631u}};
    for (const auto& t : f) {
      const int na = bitlen(t[0]), nb = bitlen(t[1]);
      // product = N * 2^(ea + eb - 252 - na - nb) = N * 2^103.
      const int sum = 355 + na + nb;
      for (int ea = sum - 254; ea <= 254; ++ea)
        for (uint32_t s = 0; s < 4; ++s) {
          const uint32_t a = enc_odd(s & 1u, t[0], na, ea);
          const uint32_t b = enc_odd(s >> 1, t[1], nb, sum - ea);
          const uint64_t N = static_cast<uint64_t>(t[0]) * t[1];
          constructed(a, b, N, "overflow-tie");
          // one binade lower the same significands are an ordinary finite tie
          constructed(a, enc_odd(s >> 1, t[1], nb, sum - ea - 1), N, "overflow-tie-1");
        }
    }
    // Biased exponents with ea + eb in [379, 384]: results from 2^125 up past
    // 2^130, i.e. the last finite binades, 2^128 exactly, and well beyond.
    for (int ea = 1; ea <= 254; ++ea)
      for (int T = 379; T <= 384; ++T) {
        const int eb = T - ea;
        if (eb < 1 || eb > 254) continue;
        for (int i = 0; i < NM; ++i)
          for (int j = 0; j < NM; ++j) {
            const uint32_t s = static_cast<uint32_t>(ea + T + i + j);
            check(dut, mk(s & 1u, ea, M[i]), mk((s >> 1) & 1u, eb, M[j]), "overflow-boundary");
          }
      }
  }
  end_phase("overflow boundary");

  // ---- 5. underflow / subnormal-result boundary ---------------------------
  {
    // ea + eb in [100, 131]: results from 2^-154 (rounds to 0) through the
    // 2^-150 round-to-zero boundary, the whole subnormal range, and the
    // subnormal/normal boundary at 2^-126.
    for (int ea = 1; ea <= 254; ++ea)
      for (int T = 100; T <= 131; ++T) {
        const int eb = T - ea;
        if (eb < 1 || eb > 254) continue;
        for (int i = 0; i < NM; ++i)
          for (int j = 0; j < NM; ++j) {
            const uint32_t s = static_cast<uint32_t>(ea + T + i + j);
            check(dut, mk(s & 1u, ea, M[i]), mk((s >> 1) & 1u, eb, M[j]), "underflow-boundary");
          }
      }
    // subnormal operand * normal, across every exponent that can bring the
    // product back into (or just below) the representable range.
    const uint32_t SUBS[] = {0x000001u, 0x000002u, 0x000003u, 0x7FFFFFu, 0x400000u,
                             0x400001u, 0x000FFFu, 0x2AAAAAu};
    for (uint32_t sub : SUBS)
      for (int eb = 100; eb <= 254; ++eb)
        for (int j = 0; j < NM; ++j)
          for (uint32_t s = 0; s < 4; ++s) {
            check(dut, mk(s & 1u, 0, sub), mk(s >> 1, eb, M[j]), "subnormal*normal");
            check(dut, mk(s >> 1, eb, M[j]), mk(s & 1u, 0, sub), "normal*subnormal");
          }
  }
  end_phase("underflow / subnormal boundary");

  // ---- 6. random ----------------------------------------------------------
  for (long n = 0; n < 3000000; ++n) {
    const uint32_t a = r32(), b = r32();
    check(dut, a, b, "rand-bits");
  }
  end_phase("random: full 32-bit patterns");

  auto rnorm = [&]() -> uint32_t {            // finite normal, any exponent
    const uint32_t r = r32();
    return mk(r >> 31, 1u + ((r >> 23) & 0xFFu) % 254u, r);
  };
  for (long n = 0; n < 3000000; ++n) {
    const uint32_t a = rnorm(), b = rnorm();
    check(dut, a, b, "rand-normal");
  }
  end_phase("random: finite normals");

  auto rsub = [&]() -> uint32_t {             // subnormal, log-uniform magnitude
    const uint32_t r = r32();
    return (r & 0x80000000u) | ((r & 0x7FFFFFu) >> (((r >> 23) & 0xFFu) % 23u));
  };
  for (long n = 0; n < 2500000; ++n) {
    const uint32_t sel = r32();
    uint32_t a = rsub(), b;
    switch (sel & 3u) {
      case 0:  b = rsub(); break;                                  // sub * sub -> ±0
      case 1:  b = rnorm(); break;                                 // sub * any normal
      default: {                                                   // result near the subnormal range
        const uint32_t r = r32();
        b = mk(r >> 31, 97u + ((r >> 23) & 0xFFu) % 71u, r);       // 2^-30 .. 2^40
      }
    }
    if (sel & 4u) { const uint32_t t = a; a = b; b = t; }
    check(dut, a, b, "rand-subnormal");
  }
  end_phase("random: subnormal-heavy");

  for (long n = 0; n < 2500000; ++n) {
    int ea, eb;
    uint32_t r;
    do {
      r = r32();
      ea = 1 + static_cast<int>(r % 254u);
      const int T = (r & 0x100u) ? 379 + static_cast<int>((r >> 9) % 6u)      // overflow edge
                                 : 100 + static_cast<int>((r >> 9) % 32u);    // underflow edge
      eb = T - ea;
    } while (eb < 1 || eb > 254);
    const uint32_t ma = r32(), mb = r32();
    check(dut, mk(ma >> 31, ea, ma), mk(mb >> 31, eb, mb), "rand-exp-limits");
  }
  end_phase("random: exponent near limits");

  delete dut;

  // ---- summary ------------------------------------------------------------
  for (const Phase& ph : phases) std::printf("  %-36s %10ld\n", ph.name, ph.count);
  std::printf("  result classes:");
  for (int k = 0; k < K_COUNT; ++k) std::printf(" [%s] %ld", KIND_NAME[k], g_kind[k]);
  std::printf("\n  subnormal results: %ld\n", g_subnormal_results);
  std::printf("  constructed ties verified by exact arithmetic: up=%ld down=%ld at-overflow=%ld\n",
              ties_up, ties_down, ties_overflow);
  std::printf("fp32_mul: checked=%ld  mismatches=%ld  host-oracle-inconsistencies=%ld  "
              "construction-errors=%ld\n",
              g_checked, g_fail, g_oracle_fail, g_construct_fail);

  bool ok = (g_fail == 0) && (g_oracle_fail == 0) && (g_construct_fail == 0);
  // The stimulus is fully deterministic, so the totals are exact. A bench
  // that silently lost a phase (or ran nothing) must not report PASS.
  const long EXPECTED_CHECKS = 13667785;
  if (g_checked != EXPECTED_CHECKS) {
    std::fprintf(stderr, "FAIL: ran %ld checks, expected exactly %ld\n", g_checked, EXPECTED_CHECKS);
    ok = false;
  }
  if (ties_up < 100000 || ties_down < 100000 || ties_overflow == 0 ||
      g_kind[K_OVERFLOW] < 100000 || g_subnormal_results < 1000000) {
    std::fprintf(stderr, "FAIL: tie / overflow / subnormal coverage collapsed\n");
    ok = false;
  }
  if (std::fegetround() != FE_TONEAREST) {
    std::fprintf(stderr, "FAIL: host rounding mode changed during the run\n");
    ok = false;
  }
  if (ok) {
    std::printf("PASS: fp32_mul bit-exact vs host IEEE-754 float multiply\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: fp32_mul\n");
  return 1;
}
