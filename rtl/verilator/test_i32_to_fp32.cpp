// Standalone bit-exact gate for the combinational i32_to_fp32.
//
// i32_to_fp32 turns every INT32 accumulator value into FP32 before the SFU
// scales it, yet it had no bench of its own after the `_pipe` wrappers were
// removed. In a bug-injection audit, truncation instead of rounding
// (`ru = 1'b0`) survived every remaining test: only magnitudes above 2^24 are
// rounded at all, and the co-simulated models rarely produce them.
//
// Oracle = the host cast `(float)int32_t` (IEEE-754 round-to-nearest-even),
// which is what NumPy's `int32.astype(float32)` in the golden model does. The
// host is checked before it is trusted (rounding mode, tie handling), every
// vector is cross-checked through the exact int32 -> double -> float route,
// and the constructed ties are checked against plain integer arithmetic.
//
// Stimulus (deterministic; random bits come straight from std::mt19937):
//   1. 0, ±1, INT32_MIN, INT32_MAX and their neighbours
//   2. all ±2^k and ±(2^k ± 1), k = 0..31
//   3. EVERY value in a ±8192 window around each rounding boundary
//      2^24 .. 2^31, both signs
//   4. constructed exact ties, both directions, for every MSB position
//      24..30, incl. the all-ones significand that carries into the next
//      exponent, with their ±1 neighbours
//   5. 11M random: uniform 32-bit, log-uniform magnitudes, tie-heavy
//
// Links ONLY i32_to_fp32 (no taccel_top).

#include "Vi32_to_fp32.h"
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
#error "test_i32_to_fp32 needs float expressions evaluated in binary32 (FLT_EVAL_METHOD == 0)"
#endif

#if defined(__GNUC__) || defined(__clang__)
#define TB_NOINLINE __attribute__((noinline))
#else
#define TB_NOINLINE
#endif

static inline uint32_t f2bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static long g_fail = 0;
static long g_checked = 0;
static long g_oracle_fail = 0;
static long g_exact = 0, g_rounded_up = 0, g_rounded_down = 0;   // by magnitude

static Vi32_to_fp32* g_dut = nullptr;

// int32 -> double is exact; kept out of line so the second route to float
// really is a different conversion sequence.
TB_NOINLINE static double to_double(int32_t a) { return static_cast<double>(a); }

static uint32_t check(int32_t a, const char* tag) {
  const float r = static_cast<float>(a);                    // the oracle
  const uint32_t exp = f2bits(r);

  const double d = to_double(a);
  const float r2 = static_cast<float>(d);                   // exact, then ONE rounding
  if (f2bits(r2) != exp) {
    if (g_oracle_fail < 10)
      std::fprintf(stderr, "HOST ORACLE INCONSISTENT [%s] a=%d direct=%08x via-double=%08x\n",
                   tag, a, exp, f2bits(r2));
    ++g_oracle_fail;
  }
  const double rd = static_cast<double>(r);
  if (rd == d) ++g_exact;
  else if (std::fabs(rd) > std::fabs(d)) ++g_rounded_up;
  else ++g_rounded_down;

  g_dut->a = static_cast<uint32_t>(a);
  g_dut->eval();
  const uint32_t got = g_dut->y;
  ++g_checked;
  if (got != exp) {
    if (g_fail < 30)
      std::fprintf(stderr, "MISMATCH [%s] a=%d (0x%08x)  got=%08x exp=%08x\n",
                   tag, a, static_cast<uint32_t>(a), got, exp);
    ++g_fail;
  }
  return exp;
}

// Checks v and -v when they fit in int32 (v is given as a wide magnitude).
static void check_pm(int64_t v, const char* tag) {
  if (v >= INT32_MIN && v <= INT32_MAX) check(static_cast<int32_t>(v), tag);
  if (v != 0 && -v >= INT32_MIN && -v <= INT32_MAX) check(static_cast<int32_t>(-v), tag);
}

static bool host_fp_ok() {
  bool ok = true;
  if (std::fegetround() != FE_TONEAREST) {
    std::fprintf(stderr, "HOST: rounding mode is not FE_TONEAREST\n");
    ok = false;
  }
  struct Probe { int32_t a; uint32_t y; const char* what; };
  const Probe probes[] = {
    {0x01000001, 0x4B800000u, "2^24+1 is a tie and must round down to even"},
    {0x01000003, 0x4B800002u, "2^24+3 is a tie and must round up to even"},
    {0x7FFFFFFF, 0x4F000000u, "INT32_MAX must round up to 2^31"},
    {INT32_MIN,  0xCF000000u, "INT32_MIN must be exactly -2^31"},
    {-0x01000001, 0xCB800000u, "-(2^24+1) must round to even, not toward -inf"},
  };
  for (const Probe& pr : probes) {
    volatile int32_t a = pr.a;
    volatile float y = static_cast<float>(a);
    if (f2bits(y) != pr.y) {
      std::fprintf(stderr, "HOST: %s: (float)%d = %08x, expected %08x\n",
                   pr.what, pr.a, f2bits(y), pr.y);
      ok = false;
    }
  }
  return ok;
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  if (!host_fp_ok()) {
    std::fprintf(stderr, "FAIL: host int->float conversion is not a valid IEEE-754 RNE oracle\n");
    return 2;
  }
  g_dut = new Vi32_to_fp32;

  struct Phase { const char* name; long count; };
  std::vector<Phase> phases;
  long phase_start = 0;
  auto end_phase = [&](const char* name) {
    phases.push_back({name, g_checked - phase_start});
    phase_start = g_checked;
  };

  // ---- 1. extremes --------------------------------------------------------
  for (int64_t v : {int64_t{0}, int64_t{1}, int64_t{2}, int64_t{3}})
    check_pm(v, "small");
  for (int32_t v : {INT32_MIN, INT32_MIN + 1, INT32_MIN + 2, INT32_MAX, INT32_MAX - 1, INT32_MAX - 2})
    check(v, "extreme");
  end_phase("extremes");

  // ---- 2. all ±2^k, ±(2^k ± 1) --------------------------------------------
  for (int k = 0; k <= 31; ++k) {
    const int64_t p = int64_t{1} << k;
    check_pm(p, "pow2");
    check_pm(p - 1, "pow2-1");
    check_pm(p + 1, "pow2+1");
  }
  end_phase("+-2^k, +-(2^k +- 1)");

  // ---- 3. a full window around every rounding boundary 2^24 .. 2^31 -------
  // Below 2^k the float spacing is 2^(k-24), above it 2^(k-23): the window
  // crosses the change of rounding granularity and (for k <= 30) many ties on
  // both sides. Values outside int32 are skipped.
  for (int k = 24; k <= 31; ++k) {
    const int64_t p = int64_t{1} << k;
    for (int64_t d = -8192; d <= 8192; ++d) check_pm(p + d, "window");
  }
  end_phase("windows around 2^24..2^31");

  // ---- 4. constructed exact ties ------------------------------------------
  // MSB at bit p (24..30): the low `drop` = p - 23 bits are discarded. A value
  // kept * 2^drop + 2^(drop-1) is exactly half-way; round-half-to-even gives
  // (kept + (kept & 1)) * 2^drop, which is checked with integer arithmetic.
  std::mt19937 rng(0x00132F32u);
  auto r32 = [&]() -> uint32_t { return static_cast<uint32_t>(rng()); };
  long ties_down = 0, ties_up = 0, ties_carry = 0;
  auto tie = [&](int p, uint32_t kept) {
    const int drop = p - 23;
    const int64_t mag = (static_cast<int64_t>(kept) << drop) | (int64_t{1} << (drop - 1));
    const int64_t rounded = static_cast<int64_t>(kept + (kept & 1u)) << drop;
    for (int s = 0; s < 2; ++s) {
      const int64_t v = s ? -mag : mag;
      const uint32_t got_exp = check(static_cast<int32_t>(v), "tie");
      // `rounded` has at most 24 significant bits, so this conversion is exact.
      const uint32_t want = f2bits(static_cast<float>(s ? -rounded : rounded));
      if (got_exp != want) {
        if (g_oracle_fail < 10)
          std::fprintf(stderr, "ORACLE vs integer arithmetic: a=%lld oracle=%08x integer=%08x\n",
                       static_cast<long long>(v), got_exp, want);
        ++g_oracle_fail;
      }
      // The neighbours are NOT ties (when at least 2 bits are dropped they are
      // inexact and round toward `kept` / `kept + 1` respectively).
      check(static_cast<int32_t>(v - 1), "tie-1");
      check(static_cast<int32_t>(v + 1), "tie+1");
    }
    if (kept == 0xFFFFFFu) ++ties_carry;
    if (kept & 1u) ++ties_up; else ++ties_down;
  };
  for (int p = 24; p <= 30; ++p) {
    for (uint32_t kept : {0x800000u, 0x800001u, 0x800002u, 0x800003u, 0xFFFFFFu, 0xFFFFFEu,
                          0xFFFFFDu, 0xC00000u, 0xBFFFFFu, 0xAAAAAAu, 0xD55555u})
      tie(p, kept);
    for (int n = 0; n < 20000; ++n) tie(p, 0x800000u | (r32() & 0x7FFFFFu));
  }
  end_phase("constructed ties (+-1 neighbours)");

  // ---- 5. random ----------------------------------------------------------
  for (long n = 0; n < 4000000; ++n) check(static_cast<int32_t>(r32()), "rand-uniform");
  end_phase("random: uniform 32-bit");

  // Log-uniform magnitude: every bit length 1..31 equally likely.
  for (long n = 0; n < 4000000; ++n) {
    const uint32_t r = r32(), q = r32();
    const int len = 1 + static_cast<int>(q % 31u);                 // 1..31
    const uint32_t mag = (1u << (len - 1)) | (r & ((1u << (len - 1)) - 1u));
    const int32_t v = static_cast<int32_t>(mag);                   // <= 2^31 - 1
    check((q & 0x80000000u) ? -v : v, "rand-log");
  }
  end_phase("random: log-uniform magnitude");

  // Tie-heavy: MSB at 24..30, the dropped bits forced onto / next to half-way.
  for (long n = 0; n < 3000000; ++n) {
    const uint32_t r = r32(), q = r32();
    const int p = 24 + static_cast<int>((q >> 4) % 7u);            // 24..30
    const int drop = p - 23;
    const uint32_t halfbit = 1u << (drop - 1);
    const uint32_t dropmask = (1u << drop) - 1u;
    uint32_t low;
    switch (q & 7u) {
      case 0: case 1: low = halfbit; break;                        // exact tie
      case 2:  low = (halfbit - 1u) & dropmask; break;             // just below (exact if drop==1)
      case 3:  low = (halfbit + 1u) & dropmask; break;             // just above (exact if drop==1)
      case 4:  low = 0u; break;                                    // exact
      case 5:  low = dropmask; break;                              // all ones: rounds up
      default: low = (q >> 8) & dropmask; break;
    }
    const uint32_t kept = 0x800000u | (r & 0x7FFFFFu);
    const int32_t v = static_cast<int32_t>((kept << drop) | low);  // < 2^31
    check((r & 0x80000000u) ? -v : v, "rand-tie");
  }
  end_phase("random: tie-heavy");

  delete g_dut;

  // ---- summary ------------------------------------------------------------
  for (const Phase& ph : phases) std::printf("  %-36s %10ld\n", ph.name, ph.count);
  std::printf("  conversions: exact=%ld rounded-up=%ld rounded-down=%ld (by magnitude)\n",
              g_exact, g_rounded_up, g_rounded_down);
  std::printf("  constructed ties verified by integer arithmetic (per sign): "
              "to-even-below=%ld to-even-above=%ld of which carry=%ld\n",
              ties_down, ties_up, ties_carry);
  std::printf("i32_to_fp32: checked=%ld  mismatches=%ld  host-oracle-inconsistencies=%ld\n",
              g_checked, g_fail, g_oracle_fail);

  bool ok = (g_fail == 0) && (g_oracle_fail == 0);
  // Deterministic stimulus => exact totals; a bench that lost a phase (or ran
  // nothing) must not report PASS.
  const long EXPECTED_CHECKS = 12086438;
  if (g_checked != EXPECTED_CHECKS) {
    std::fprintf(stderr, "FAIL: ran %ld checks, expected exactly %ld\n", g_checked, EXPECTED_CHECKS);
    ok = false;
  }
  if (ties_down < 50000 || ties_up < 50000 || ties_carry < 7 ||
      g_rounded_up < 1000000 || g_rounded_down < 1000000) {
    std::fprintf(stderr, "FAIL: tie / rounding coverage collapsed\n");
    ok = false;
  }
  if (std::fegetround() != FE_TONEAREST) {
    std::fprintf(stderr, "FAIL: host rounding mode changed during the run\n");
    ok = false;
  }
  if (ok) {
    std::printf("PASS: i32_to_fp32 bit-exact vs host (float)int32_t\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: i32_to_fp32\n");
  return 1;
}
