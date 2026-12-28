// Standalone bit-exact gate for the 18-stage pipelined fp32_exp_p18.
//
// Golden = the COMBINATIONAL fp32_exp RTL (not std::exp): fp32_exp is a banded
// approximation, and this module is a PURE RETIMING of it, so the pipeline must
// be BYTE-IDENTICAL to the combinational core over directed edge cases + millions
// of randomized inputs. The harness (fp32_exp_p18_tb.sv) drives one `a` per cycle
// into both; y_pipe (valid LATENCY=18 later) is compared to the y_comb that was
// captured when that `a` was presented (an in-flight deque handles the latency).
//
// ACCURACY ENVELOPE (independent of the RTL). The bit-exact gate above is
// RTL-vs-RTL, so a defect shared by fp32_exp and fp32_exp_p18 — e.g. the same
// wrong polynomial coefficient in both — is invisible to it (a bug-injection
// audit did exactly that and this bench stayed green). Every pipelined output
// is therefore ALSO compared with host binary64 std::exp(x):
//   * true result normal in binary32 : error in FP32 ULPs and relative error
//   * true result below 2^-126       : error in units of 2^-149 (the RTL
//                                      truncates into the subnormal range)
//   * true result overflows binary32 : the RTL must return +Inf exactly
//   * NaN input                      : the RTL must return 0x7FC00000
// The bounds are FROZEN AT THE MEASURED MAXIMA of the deterministic envelope
// phases (dense value sweep, bit-pattern sweeps, range-reduction boundaries,
// saturation thresholds, fixed-grid randoms) — see EXP_ENV_* below. The three
// legacy random phases draw from std::uniform_*_distribution, whose values
// are implementation-defined, so their samples are measured and reported but
// not gated (a bound frozen at a measured maximum must not depend on which
// standard library generated the stimulus).
//
// Links ONLY the fp32 primitives (fp32_add/mul/exp/exp_p18) — no taccel_top.

#include "Vfp32_exp_p18_tb.h"
#include "verilated.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

static int  g_fail = 0;
static long g_checked = 0;

static inline float    bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2bits(float f)     { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static Vfp32_exp_p18_tb* g_dut = nullptr;

struct Exp { uint32_t a; uint32_t y_comb; const char* tag; bool gate; };
static std::deque<Exp> g_inflight;

// ---------------------------------------------------------------------------
// Accuracy envelope vs host binary64 exp().
// ---------------------------------------------------------------------------
// FROZEN BOUNDS = measured maxima over the gated (deterministic) phases on the
// unmodified RTL, rounded up in the last kept digit so that a last-bit
// difference between host libm implementations cannot flip the gate. They
// were measured first and frozen afterwards, not chosen in advance.
//
//   measured 2026-12-28 on 8,671,380 gated samples (glibc binary64 exp):
//     normal results   max 3.018209 ULP    at a=0x40A65E0A (x =   5.19897938)
//                      max 2.543204e-07 rel at the same input
//                      (max distance to the correctly rounded float: 3 codes)
//     results < 2^-126 max 1.999935 x 2^-149 at a=0xC2CD2BF0 (x = -102.585815)
//   frozen:            3.019 ULP, 2.544e-07 relative, 2.000 x 2^-149
//
// (For reference the 9,000,000 legacy random samples measured 3.009557 ULP,
// 2.536456e-07 and 1.999965 x 2^-149 on this host — inside the same bounds.)
static const double EXP_ENV_MAX_ULP_NORMAL = 3.019;      // FP32 ULPs, normal results
static const double EXP_ENV_MAX_REL_NORMAL = 2.544e-07;  // relative,  normal results
static const double EXP_ENV_MAX_ULP_TINY   = 2.000;      // units of 2^-149, results < 2^-126

struct Envelope {
  long   n_normal = 0, n_tiny = 0, n_overflow = 0, n_nan = 0;
  long   class_mismatch = 0;   // RTL NaN/Inf/negative where exp(x) is finite, or the reverse
  long   violations = 0;       // samples beyond a frozen bound
  double max_ulp = 0.0;   uint32_t arg_ulp = 0;
  double max_rel = 0.0;   uint32_t arg_rel = 0;
  double max_tiny = 0.0;  uint32_t arg_tiny = 0;
  long   max_bits = 0;         // max |bits(y) - bits((float)exp(x))| over normal results
};
static Envelope g_env_gate;    // deterministic phases: asserted
static Envelope g_env_info;    // legacy std::uniform_*_distribution phases: reported only
static bool     g_gate = true; // which of the two the next step() belongs to
static int      g_env_printed = 0;

static void envelope_check(const Exp& e, uint32_t y) {
  Envelope& env = e.gate ? g_env_gate : g_env_info;
  const float xf = bits2f(e.a);
  if (std::isnan(xf)) {
    ++env.n_nan;
    if (y != 0x7FC00000u) {
      ++env.class_mismatch;
      if (e.gate && g_env_printed++ < 20)
        std::printf("ENVELOPE [%s] a=%08x (NaN): expected 7fc00000, RTL=%08x\n", e.tag, e.a, y);
    }
    return;
  }
  const double ref = std::exp(static_cast<double>(xf));
  // Round-to-nearest-even gives +Inf from FLT_MAX + half an ULP upwards.
  static const double FP32_OVERFLOW = std::ldexp(2.0 - std::ldexp(1.0, -24), 127);
  const bool y_pos_finite = (y & 0x80000000u) == 0 && (y & 0x7F800000u) != 0x7F800000u;
  if (ref >= FP32_OVERFLOW) {                   // exp(x) overflows binary32
    ++env.n_overflow;
    if (y != 0x7F800000u) {
      ++env.class_mismatch;
      if (e.gate && g_env_printed++ < 20)
        std::printf("ENVELOPE [%s] a=%08x (%.9g): exp overflows FP32 but RTL=%08x\n",
                    e.tag, e.a, xf, y);
    }
    return;
  }
  if (!y_pos_finite) {                          // true result is finite and positive
    ++env.class_mismatch;
    if (e.gate && g_env_printed++ < 20)
      std::printf("ENVELOPE [%s] a=%08x (%.9g): exp=%.9g is finite but RTL=%08x\n",
                  e.tag, e.a, xf, ref, y);
    return;
  }
  const double err = std::fabs(static_cast<double>(bits2f(y)) - ref);
  if (ref >= static_cast<double>(FLT_MIN)) {    // normal result
    ++env.n_normal;
    const double ulp = std::ldexp(1.0, std::ilogb(ref) - 23);
    const double e_ulp = err / ulp, e_rel = err / ref;
    if (e_ulp > env.max_ulp) { env.max_ulp = e_ulp; env.arg_ulp = e.a; }
    if (e_rel > env.max_rel) { env.max_rel = e_rel; env.arg_rel = e.a; }
    const long db = std::labs(static_cast<long>(y) - static_cast<long>(f2bits(static_cast<float>(ref))));
    if (db > env.max_bits) env.max_bits = db;
    if (e.gate && (e_ulp > EXP_ENV_MAX_ULP_NORMAL || e_rel > EXP_ENV_MAX_REL_NORMAL)) {
      ++env.violations;
      if (g_env_printed++ < 20)
        std::printf("ENVELOPE [%s] a=%08x (%.9g): RTL=%08x (%.9g) exp=%.17g  err=%.4f ULP, rel=%.4e\n",
                    e.tag, e.a, xf, y, bits2f(y), ref, e_ulp, e_rel);
    }
  } else {                                      // subnormal or zero result
    ++env.n_tiny;
    const double e_tiny = std::ldexp(err, 149);
    if (e_tiny > env.max_tiny) { env.max_tiny = e_tiny; env.arg_tiny = e.a; }
    if (e.gate && e_tiny > EXP_ENV_MAX_ULP_TINY) {
      ++env.violations;
      if (g_env_printed++ < 20)
        std::printf("ENVELOPE [%s] a=%08x (%.9g): RTL=%08x (%.9g) exp=%.17g  err=%.4f x 2^-149\n",
                    e.tag, e.a, xf, y, bits2f(y), ref, e_tiny);
    }
  }
}

static void envelope_report(const char* name, const Envelope& env) {
  std::printf("  %s: normal=%ld tiny=%ld overflow=%ld nan=%ld  class-mismatches=%ld\n",
              name, env.n_normal, env.n_tiny, env.n_overflow, env.n_nan, env.class_mismatch);
  std::printf("    normal results : max %.6f ULP at a=%08x (%.9g); max rel %.6e at a=%08x (%.9g); "
              "max |bit distance to (float)exp| = %ld\n",
              env.max_ulp, env.arg_ulp, bits2f(env.arg_ulp),
              env.max_rel, env.arg_rel, bits2f(env.arg_rel), env.max_bits);
  std::printf("    results < 2^-126: max %.6f x 2^-149 at a=%08x (%.9g)\n",
              env.max_tiny, env.arg_tiny, bits2f(env.arg_tiny));
}

// x = n * 2^-frac. Exact for |n| < 2^24, so this stimulus is bit-identical on
// every platform (no rounding, nothing for a compiler to contract).
static inline uint32_t fixed_bits(int32_t n, int frac) {
  return f2bits(std::ldexp(static_cast<float>(n), -frac));
}

static void tick() {
  g_dut->clk = 0; g_dut->eval();
  g_dut->clk = 1; g_dut->eval();
}

// Drive one input, then advance one cycle; check any output that becomes valid.
static void step(uint32_t a, const char* tag) {
  g_dut->valid_in = 1;
  g_dut->a = a;
  g_dut->eval();  // settle combinational y_comb for THIS a
  uint32_t y_comb_now = g_dut->y_comb;
  g_inflight.push_back({a, y_comb_now, tag, g_gate});

  tick();

  if (g_dut->valid_out) {
    Exp e = g_inflight.front();
    g_inflight.pop_front();
    uint32_t got = g_dut->y_pipe;
    g_checked++;
    if (got != e.y_comb) {
      if (g_fail < 40) {
        std::printf("MISMATCH [%s] a=%08x  pipe=%08x (%.9g)  comb=%08x (%.9g)\n",
                    e.tag, e.a, got, bits2f(got), e.y_comb, bits2f(e.y_comb));
      }
      g_fail++;
    }
    envelope_check(e, got);
  }
}

// Drain the remaining in-flight results after the input stream ends.
static void drain() {
  while (!g_inflight.empty()) {
    g_dut->valid_in = 0;
    g_dut->eval();
    tick();
    if (g_dut->valid_out) {
      Exp e = g_inflight.front();
      g_inflight.pop_front();
      uint32_t got = g_dut->y_pipe;
      g_checked++;
      if (got != e.y_comb) {
        if (g_fail < 40)
          std::printf("MISMATCH(drain) [%s] a=%08x  pipe=%08x  comb=%08x\n",
                      e.tag, e.a, got, e.y_comb);
        g_fail++;
      }
      envelope_check(e, got);
    }
  }
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  g_dut = new Vfp32_exp_p18_tb;

  // Reset.
  g_dut->rst_n = 0; g_dut->valid_in = 0; g_dut->a = 0; g_dut->clk = 0;
  g_dut->eval();
  for (int i = 0; i < 4; ++i) tick();
  g_dut->rst_n = 1; g_dut->eval();

  // --- Directed edge cases (exp saturations, specials, boundaries) ---
  std::vector<uint32_t> directed = {
    0x00000000u,                 // +0 -> 1
    0x80000000u,                 // -0 -> 1
    0x3F800000u,                 // 1.0
    0xBF800000u,                 // -1.0
    0x40000000u,                 // 2.0
    0xC0000000u,                 // -2.0
    0x7F800000u,                 // +inf -> +inf
    0xFF800000u,                 // -inf -> +0
    0x7FC00000u,                 // qNaN -> qNaN
    0x7FA00000u,                 // sNaN -> qNaN
    0x42B17218u,                 // ~88.72 overflow boundary
    0x42B17219u,                 // just past overflow -> +inf
    0x42CFF1B5u,                 // underflow-to-subnormal boundary
    0xC2B17218u,                 // -88.72
    0xC2CFF1B5u,                 // -103.97 underflow
    0xC3000000u,                 // -128
    0x43000000u,                 //  128 -> +inf
    0x3DCCCCCDu,                 // 0.1
    0xBDCCCCCDu,                 // -0.1
    0x40490FDBu,                 // pi
    0xC0490FDBu,                 // -pi
    0x00000001u,                 // smallest subnormal
    0x007FFFFFu,                 // largest subnormal
    0x33800000u,                 // ~5.96e-8 (tiny positive)
  };
  for (uint32_t a : directed) step(a, "directed");

  // The three random phases below are the ORIGINAL stream and are kept as they
  // were (9,000,024 bit-exact checks with the directed list). Their values come
  // from std::uniform_*_distribution, so they are not envelope-gated.
  g_gate = false;
  // --- Randomized: uniform over the interesting exp input range [-104, 104] ---
  std::mt19937 rng(0xC0FFEEu);
  std::uniform_real_distribution<float> ur(-104.0f, 104.0f);
  for (long i = 0; i < 4000000; ++i) {
    float x = ur(rng);
    step(f2bits(x), "rand-range");
  }
  // --- Randomized: full 32-bit bit patterns (specials, huge, denormal) ---
  std::uniform_int_distribution<uint32_t> ubits(0, 0xFFFFFFFFu);
  for (long i = 0; i < 4000000; ++i) {
    step(ubits(rng), "rand-bits");
  }
  // --- Randomized: near the saturation boundaries (dense) ---
  std::uniform_real_distribution<float> ubound(87.0f, 90.0f);
  for (long i = 0; i < 500000; ++i) {
    float x = ubound(rng);
    step(f2bits(x),  "bound+");
    step(f2bits(-x), "bound-");
  }
  g_gate = true;
  const long legacy_inputs = static_cast<long>(directed.size()) + 4000000 + 4000000 + 2 * 500000;
  long envelope_inputs = 0;

  // ======================= envelope phases (deterministic) ==================
  // Everything from here on is exact-by-construction stimulus (integers scaled
  // by powers of two, explicit bit patterns, raw mt19937 words), drawn from a
  // SEPARATE generator so the legacy stream above is untouched.
  auto estep = [&](uint32_t a, const char* tag) { step(a, tag); ++envelope_inputs; };

  // --- E1: dense value sweep of the whole valid range, [-104, 89] step 2^-13 --
  for (int32_t n = -104 * 8192; n <= 89 * 8192; ++n) estep(fixed_bits(n, 13), "env-sweep");

  // --- E2: bit-pattern sweeps (full-width mantissas), both signs ------------
  //     |x| in [2^-8, 104]: every 61st float;  |x| < 2^-8: every 4001st float.
  for (uint32_t b = 0x3B800000u; b <= 0x42D00000u; b += 61u) {
    estep(b, "env-bits+");
    estep(b | 0x80000000u, "env-bits-");
  }
  for (uint32_t b = 0x00000000u; b < 0x3B800000u; b += 4001u) {
    estep(b, "env-tiny+");
    estep(b | 0x80000000u, "env-tiny-");
  }

  // --- E3: range-reduction boundaries x = (k + 1/2) ln2, +-64 floats --------
  //     |r| is largest there (worst case for the polynomial) and k switches.
  for (int k = -151; k <= 128; ++k) {
    const float xb = static_cast<float>((static_cast<double>(k) + 0.5) * 0.693147180559945309417232);
    const uint32_t c = f2bits(xb);
    for (int d = -64; d <= 64; ++d) estep(c + static_cast<uint32_t>(d), "env-kbound");
  }

  // --- E4: saturation / regime thresholds, +-4096 floats --------------------
  //     0x42B17218 overflow, 0xC2CFF1B5 underflow to 0, 0xC2AEAC50 = -87.3365
  //     (result leaves the normal range), and the floats around +-0.
  for (uint32_t c : {0x42B17218u, 0xC2CFF1B5u, 0xC2AEAC50u})
    for (int d = -4096; d <= 4096; ++d) estep(c + static_cast<uint32_t>(d), "env-threshold");
  for (uint32_t b = 0; b <= 4096u; ++b) {
    estep(b, "env-zero+");
    estep(b | 0x80000000u, "env-zero-");
  }

  // --- E5: random on a fixed 2^-17 grid (every float in [64, 104) is on it) --
  std::mt19937 erng(0x0E7E10BEu);
  auto uniform_grid = [&](int32_t lo, int32_t hi) -> uint32_t {   // [lo, hi) in units of 2^-17
    const uint64_t span = static_cast<uint64_t>(hi - lo) << 17;
    const uint64_t r = static_cast<uint32_t>(erng());
    return fixed_bits(static_cast<int32_t>(static_cast<int64_t>(lo) * 131072 +
                                           static_cast<int64_t>((r * span) >> 32)), 17);
  };
  for (long i = 0; i < 2000000; ++i) estep(uniform_grid(-104, 89), "env-rand");
  for (long i = 0; i < 500000; ++i)  estep(uniform_grid(-104, -87), "env-rand-subnormal");

  drain();

  std::printf("fp32_exp_p18 bit-exact gate: checked=%ld  fails=%d\n", g_checked, g_fail);
  std::printf("  legacy stream=%ld  envelope phases=%ld\n", legacy_inputs, envelope_inputs);
  std::printf("accuracy envelope vs host binary64 exp():\n");
  envelope_report("gated (deterministic phases)", g_env_gate);
  envelope_report("legacy random phases (reported, not gated)", g_env_info);
  std::printf("  frozen bounds: normal <= %.3f ULP and <= %.3e relative; tiny <= %.3f x 2^-149\n",
              EXP_ENV_MAX_ULP_NORMAL, EXP_ENV_MAX_REL_NORMAL, EXP_ENV_MAX_ULP_TINY);
  std::printf("  envelope violations=%ld  class mismatches=%ld\n",
              g_env_gate.violations, g_env_gate.class_mismatch);
  delete g_dut;

  bool ok = (g_fail == 0);
  if (g_env_gate.violations != 0 || g_env_gate.class_mismatch != 0) {
    std::printf("FAIL: accuracy envelope violated\n");
    ok = false;
  }
  // The stimulus is deterministic, so the totals are exact: the gate must not
  // be able to pass having lost a phase (or having checked nothing).
  const long EXPECTED_ENVELOPE_INPUTS = 8671356;
  const long gated = g_env_gate.n_normal + g_env_gate.n_tiny + g_env_gate.n_overflow + g_env_gate.n_nan;
  if (legacy_inputs != 9000024 || envelope_inputs != EXPECTED_ENVELOPE_INPUTS ||
      g_checked != legacy_inputs + envelope_inputs ||
      gated != envelope_inputs + static_cast<long>(directed.size())) {
    std::printf("FAIL: check counts are off (checked=%ld legacy=%ld envelope=%ld gated=%ld)\n",
                g_checked, legacy_inputs, envelope_inputs, gated);
    ok = false;
  }
  if (!ok) { std::printf("FAIL\n"); return 1; }
  std::printf("PASS (byte-identical to combinational fp32_exp; inside the frozen accuracy envelope)\n");
  return 0;
}
