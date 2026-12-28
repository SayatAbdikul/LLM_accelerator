// Standalone bit-exact gate for the 33-stage pipelined fp32_gelu_p33.
//
// Golden = the COMBINATIONAL fp32_gelu_new RTL (not a host-float GELU):
// fp32_gelu_new is a measured-band approximation (freeze §7), and this module
// is a PURE RETIMING of it, so the pipeline must be BYTE-IDENTICAL to the
// combinational core over directed edge cases + millions of randomized inputs.
// The harness (fp32_gelu_p33_tb.sv) drives one `a` per cycle into both; y_pipe
// (valid LATENCY=33 later) is compared to the y_comb that was captured when
// that `a` was presented. Timestamped expectations check valid_out every cycle,
// including bubbles and a bounded empty-pipeline drain, not merely FIFO order.
//
// BUBBLE COVERAGE is not optional here. fp32_gelu_p33 carries a 32-deep `x`
// delay line whose taps (1, 3, 32) must stay aligned with the arithmetic under
// arbitrary stall patterns — that alignment is the module's core invariant, and
// a wrong tap or a stray clock-enable shows up ONLY when valid_in has gaps in
// it. The bubble phase drives fresh random garbage on `a` while valid_in is
// low, so any leakage of an unfed operand into a live result is caught.
//
// ACCURACY ENVELOPE (independent of the RTL). The bit-exact gate above is
// RTL-vs-RTL, so a defect shared by fp32_gelu_new and fp32_gelu_p33 — e.g. the
// same wrong constant in both — is invisible to it (a bug-injection audit did
// exactly that and this bench stayed green). Every output for a finite input
// is therefore ALSO compared with the golden model's tanh formula evaluated in
// host binary64 (see gelu_ref below), per unit-wide band of x:
//   * true result normal in binary32 : error in FP32 ULPs and relative error
//   * true result below 2^-126       : error in units of 2^-149
// and, for the 65,536 FP16 values (the complete input space of the GELU op in
// the chip, which has FP16 I/O), as the distance in FP16 codes after both the
// RTL result and the reference are rounded to FP16. The bounds are FROZEN AT
// THE MEASURED MAXIMA (GELU_ENV below): they were measured first and frozen
// afterwards. All stimulus is deterministic — raw std::mt19937 words mapped to
// floats by exact integer/power-of-two arithmetic, no std::uniform_*_distribution
// (whose output is implementation-defined) — so the maxima are reproducible.
//
// Links ONLY the fp32 primitives (add/mul/exp/exp_p18/div/div_p6/gelu_new/
// gelu_p33) — no taccel_top.
//
// Usage: ./Vfp32_gelu_p33_tb [--quick] [--dump-fp16 FILE]
//   --quick      shrinks the random phases ~20x for a fast smoke; the committed
//                gate runs the full stream.
//   --dump-fp16  writes "<input bits> <output bits>" for each of the 65,536
//                FP16 inputs (hex, one per line), for offline comparison with
//                the Python golden model.

#include "Vfp32_gelu_p33_tb.h"
#include "verilated.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

static int  g_fail = 0;
static long g_checked = 0;
static long g_tail_checked = 0;
static long g_finite_checked = 0;
static long g_nan_checked = 0;
static long g_inputs = 0;
static long g_valid_checked = 0;
static constexpr uint64_t LATENCY = 33;
static uint64_t g_cycle = 0;  // Number of completed rising edges, including reset.

static inline float    bits2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2bits(float f)    { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static Vfp32_gelu_p33_tb* g_dut = nullptr;

struct Exp { uint32_t a; uint32_t y_comb; const char* tag; uint64_t due_cycle; bool fp16; };
static std::deque<Exp> g_inflight;

// ---------------------------------------------------------------------------
// Accuracy envelope vs the golden model's GELU formula evaluated in binary64.
// ---------------------------------------------------------------------------
// Reference (software/taccel/golden_model/simulator.py, _exec_gelu_fp32):
//     gelu(x) = x * 0.5 * (1 + tanh(K * (x + C * x^3)))
//     K = np.float32(np.sqrt(2/np.pi)) = 0x3F4C422A
//     C = np.float32(0.044715)         = 0x3D372713
// evaluated here in binary64 with those same two float32 constants. The
// literal form cancels catastrophically for x << 0 (tanh -> -1), so the
// reference uses the algebraically identical x / (1 + exp(-2z)); the two
// forms are cross-checked against each other wherever the literal one is well
// conditioned (z >= -4), so an algebra slip in the reference cannot hide.
static const double GELU_K = bits2f(0x3F4C422Au);
static const double GELU_C = bits2f(0x3D372713u);

static inline double gelu_z(double x)   { return GELU_K * (x + GELU_C * x * x * x); }
static inline double gelu_ref(double x) { return x / (1.0 + std::exp(-2.0 * gelu_z(x))); }

// Bands of x: [0] x < -11, [1..21] [k, k+1) for k = -11..9, [22] x >= 10.
// The error of ANY binary32 evaluation grows towards x = -10 (the result is
// x*exp(2z), so the relative error of z is amplified by |2z| ~ 90), which is
// why one global number would say nothing about the central bands.
static const int NBANDS = 23;
static int band_of(float x) {
  if (x < -11.0f) return 0;
  if (x >= 10.0f) return NBANDS - 1;
  return 12 + static_cast<int>(std::floor(static_cast<double>(x)));
}
struct BandBound { double ulp, rel, tiny; };
struct BandStat {
  long     n_normal = 0, n_tiny = 0;
  double   max_ulp = 0.0, max_rel = 0.0, max_tiny = 0.0;
  uint32_t arg_ulp = 0, arg_rel = 0, arg_tiny = 0;
};
static BandStat g_band[NBANDS];

// FROZEN BOUNDS: {FP32 ULPs, relative, units of 2^-149} per band = the maxima
// measured on the unmodified RTL (2026-12-28; glibc binary64 exp; the larger
// of the full stream, 9,472,540 finite inputs, and the --quick stream), rounded
// up in the last kept digit so that a last-bit difference between host libm
// implementations cannot flip the gate. Measured first, frozen afterwards.
// A 0 bound means no result of that kind exists in the band (x < -11 never
// gives a normal result; only |x| < 1 and x < -10 give results below 2^-126).
// From x = 6 upwards the RTL returns x itself, and so does the formula to
// within 2e-10 relative; the 0.001 ULP / 2e-10 rows say exactly that.
static const BandBound GELU_ENV[NBANDS] = {
  //  frozen:  ULP     relative   x2^-149       measured:   ULP        relative       x2^-149    band of x
  {    0.000, 0.000e+00,    0.002},   //           -             -    0.001059    x < -11
  {  292.785, 2.014e-05,  148.186},   //  292.784072  2.013359e-05  148.185917    [-11, -10)
  {  315.612, 1.915e-05,    0.000},   //  315.611095  1.914642e-05           -    [-10, -9)
  {  244.455, 1.656e-05,    0.000},   //  244.454159  1.655078e-05           -    [-9, -8)
  {  141.119, 9.089e-06,    0.000},   //  141.118134  9.088572e-06           -    [-8, -7)
  {  128.770, 8.217e-06,    0.000},   //  128.769238  8.216144e-06           -    [-7, -6)
  {   71.746, 4.886e-06,    0.000},   //   71.745370  4.885809e-06           -    [-6, -5)
  {   57.524, 3.628e-06,    0.000},   //   57.523345  3.627007e-06           -    [-5, -4)
  {   32.890, 2.172e-06,    0.000},   //   32.889371  2.171254e-06           -    [-4, -3)
  {   20.107, 1.434e-06,    0.000},   //   20.106244  1.433040e-06           -    [-3, -2)
  {   10.693, 7.007e-07,    0.000},   //   10.692930  7.006548e-07           -    [-2, -1)
  {    4.802, 4.282e-07,    0.501},   //    4.801083  4.281343e-07    0.500000    [-1, 0)
  {    2.884, 2.156e-07,    0.501},   //    2.883081  2.155059e-07    0.500000    [0, 1)
  {    1.915, 1.750e-07,    0.000},   //    1.914431  1.749457e-07           -    [1, 2)
  {    1.382, 1.405e-07,    0.000},   //    1.381701  1.404660e-07           -    [2, 3)
  {    1.128, 8.792e-08,    0.000},   //    1.127619  8.791401e-08           -    [3, 4)
  {    0.892, 1.055e-07,    0.000},   //    0.891109  1.054953e-07           -    [4, 5)
  {    0.684, 6.441e-08,    0.000},   //    0.683651  6.440748e-08           -    [5, 6)
  {    0.001, 2.000e-10,    0.000},   //    0.000177  1.406608e-11           -    [6, 7)
  {    0.001, 2.000e-10,    0.000},   //    0.000000  2.537653e-16           -    [7, 8)
  {    0.001, 2.000e-10,    0.000},   //    0.000000  0.000000e+00           -    [8, 9)
  {    0.001, 2.000e-10,    0.000},   //    0.000000  0.000000e+00           -    [9, 10)
  {    0.001, 2.000e-10,    0.000},   //    0.000000  0.000000e+00           -    x >= 10
};
// FROZEN: max FP16 code distance between round16(RTL) and round16(reference)
// over all 63,488 finite FP16 inputs. Measured: 63,480 inputs at distance 0,
// 8 at distance 1, none further (the project's GELU band is 3 FP16 ULP).
static const long GELU_ENV_FP16_MAX_CODE_DISTANCE = 1;

static long   g_env_finite = 0;        // finite inputs measured
static long   g_env_violations = 0;    // beyond a frozen bound
static long   g_env_sign_bad = 0;      // sign(y) != sign(x) for finite x
static long   g_env_neginf = 0, g_env_neginf_bad = 0;   // -Inf must give NaN (as the golden)
static long   g_env_posinf = 0;        // +Inf -> +Inf is asserted by the positive-tail check
static long   g_ref_cross = 0, g_ref_cross_bad = 0;     // literal-vs-stable reference self-check
static double g_ref_cross_max = 0.0;
static long   g_h_finite = 0, g_h_hist[5] = {0, 0, 0, 0, 0}, g_h_max = 0;
static uint32_t g_h_arg = 0;
static int    g_env_printed = 0;
static std::FILE* g_dump = nullptr;

// Signed ordinal of the FP16 value nearest to v (round-to-nearest-even):
// consecutive FP16 values have consecutive ordinals, so a difference of
// ordinals is a distance in FP16 codes ("FP16 ULPs"). 0x7C00 = rounds to Inf.
static long fp16_ordinal(double v) {
  const double a = std::fabs(v);
  long idx;
  if (a < std::ldexp(1.0, -14)) {
    idx = std::lrint(std::ldexp(a, 24));               // subnormal grid, 2^-24
  } else {
    const int e = std::ilogb(a);
    idx = (static_cast<long>(e + 14) << 10) + std::lrint(std::ldexp(a, 10 - e));
  }
  if (idx > 0x7C00) idx = 0x7C00;
  return std::signbit(v) ? -idx : idx;
}

// Exact FP16 -> FP32 widening of the 16-bit code h.
static uint32_t fp16_code_to_fp32_bits(uint32_t h) {
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
  if (e == 0x1Fu) return s | 0x7F800000u | (m << 13);
  if (e != 0u)    return s | ((e + 112u) << 23) | (m << 13);
  return s | f2bits(std::ldexp(static_cast<float>(m), -24));   // subnormal or zero: m * 2^-24
}

static void envelope_check(const Exp& e, uint32_t y) {
  const float xf = bits2f(e.a);
  if (std::isnan(xf)) return;                // NaN -> NaN is asserted in collect()
  const bool y_nan = (y & 0x7f800000u) == 0x7f800000u && (y & 0x007fffffu) != 0;
  if (std::isinf(xf)) {
    if (xf < 0) {                            // golden: -inf * 0.5 * (1 + tanh(-inf)) = -inf * 0 = NaN
      ++g_env_neginf;
      if (!y_nan) {
        ++g_env_neginf_bad;
        if (g_env_printed++ < 20) std::printf("ENVELOPE [%s] a=%08x (-inf): expected NaN, RTL=%08x\n", e.tag, e.a, y);
      }
    }
    else ++g_env_posinf;                     // +inf -> +inf is the positive-tail check
    return;
  }
  ++g_env_finite;
  const double x = xf;
  const double z = gelu_z(x);
  const double ref = gelu_ref(x);
  if (z >= -4.0) {
    const double lit = x * 0.5 * (1.0 + std::tanh(z));
    const double d = std::fabs(lit - ref);
    ++g_ref_cross;
    if (ref != 0.0 && d / std::fabs(ref) > g_ref_cross_max) g_ref_cross_max = d / std::fabs(ref);
    if (!(d <= 1e-11 * std::fabs(ref))) ++g_ref_cross_bad;
  }
  if ((y >> 31) != (e.a >> 31)) {
    ++g_env_sign_bad;
    if (g_env_printed++ < 20) std::printf("ENVELOPE [%s] a=%08x (%.9g): sign of RTL result %08x differs from sign of x\n", e.tag, e.a, xf, y);
  }
  const double yv = bits2f(y);
  const double err = std::fabs(yv - ref);
  const int bi = band_of(xf);
  BandStat& b = g_band[bi];
  const BandBound& lim = GELU_ENV[bi];
  if (std::fabs(ref) >= static_cast<double>(FLT_MIN)) {       // normal result
    ++b.n_normal;
    const double e_ulp = err / std::ldexp(1.0, std::ilogb(ref) - 23);
    const double e_rel = err / std::fabs(ref);
    if (e_ulp > b.max_ulp) { b.max_ulp = e_ulp; b.arg_ulp = e.a; }
    if (e_rel > b.max_rel) { b.max_rel = e_rel; b.arg_rel = e.a; }
    if (!(e_ulp <= lim.ulp) || !(e_rel <= lim.rel)) {
      ++g_env_violations;
      if (g_env_printed++ < 20)
        std::printf("ENVELOPE [%s] a=%08x (%.9g): RTL=%08x (%.9g) ref=%.17g  err=%.4f ULP (bound %.3f), rel=%.4e (bound %.4e)\n",
                    e.tag, e.a, xf, y, bits2f(y), ref, e_ulp, lim.ulp, e_rel, lim.rel);
    }
  } else {                                                    // subnormal or zero result
    ++b.n_tiny;
    const double e_tiny = std::ldexp(err, 149);
    if (e_tiny > b.max_tiny) { b.max_tiny = e_tiny; b.arg_tiny = e.a; }
    if (!(e_tiny <= lim.tiny)) {
      ++g_env_violations;
      if (g_env_printed++ < 20)
        std::printf("ENVELOPE [%s] a=%08x (%.9g): RTL=%08x (%.9g) ref=%.17g  err=%.4f x 2^-149 (bound %.3f)\n",
                    e.tag, e.a, xf, y, bits2f(y), ref, e_tiny, lim.tiny);
    }
  }
  if (e.fp16 && std::isfinite(yv)) {         // FP16 view: what the chip's FP16 output sees
    ++g_h_finite;
    const long d = std::labs(fp16_ordinal(yv) - fp16_ordinal(ref));
    ++g_h_hist[d > 4 ? 4 : d];
    if (d > g_h_max) { g_h_max = d; g_h_arg = e.a; }
    if (d > GELU_ENV_FP16_MAX_CODE_DISTANCE) {
      ++g_env_violations;
      if (g_env_printed++ < 20)
        std::printf("ENVELOPE [%s] a=%08x (%.9g): RTL=%08x (%.9g) ref=%.17g  FP16 code distance %ld (bound %ld)\n",
                    e.tag, e.a, xf, y, bits2f(y), ref, d, GELU_ENV_FP16_MAX_CODE_DISTANCE);
    }
  }
}

static void tick() {
  g_dut->clk = 0; g_dut->eval();
  g_dut->clk = 1; g_dut->eval();
  ++g_cycle;
}

static void collect(const char* where) {
  const bool expected_valid = !g_inflight.empty() &&
                              g_inflight.front().due_cycle == g_cycle;
  const bool actual_valid = g_dut->valid_out != 0;
  ++g_valid_checked;
  if (actual_valid != expected_valid) {
    if (g_fail < 40)
      std::printf("VALID MISMATCH%s cycle=%llu expected=%d actual=%d\n",
                  where, static_cast<unsigned long long>(g_cycle),
                  int(expected_valid), int(actual_valid));
    ++g_fail;
  }
  // Retire by the specified cycle even when the DUT misses its valid pulse.
  // An extra pulse must not consume a future expectation or read an empty FIFO.
  if (!expected_valid) return;
  Exp e = g_inflight.front();
  g_inflight.pop_front();
  if (!actual_valid) return;
  uint32_t got = g_dut->y_pipe;
  g_checked++;
  if (got != e.y_comb) {
    if (g_fail < 40) {
      std::printf("MISMATCH%s [%s] a=%08x (%.9g)  pipe=%08x (%.9g)  comb=%08x (%.9g)\n",
                  where, e.tag, e.a, bits2f(e.a), got, bits2f(got),
                  e.y_comb, bits2f(e.y_comb));
    }
    g_fail++;
  }
  // Independent mathematical oracle, not RTL-vs-RTL agreement: for x>=10,
  // tanh's positive tail rounds to1 in FP32, so GELU(x) is exactly x. This
  // catches the prior exp-overflow Inf/Inf bug even if BOTH RTL variants agree.
  if (e.a >= 0x41200000u && e.a <= 0x7f800000u) {
    ++g_tail_checked;
    if (got != e.a || e.y_comb != e.a) {
      if (g_fail < 40)
        std::printf("TAIL MISMATCH [%s] a=%08x pipe=%08x comb=%08x expected=x\n",
                    e.tag, e.a, got, e.y_comb);
      ++g_fail;
    }
  }
  if ((e.a & 0x7f800000u) != 0x7f800000u) {
    ++g_finite_checked;
    if ((got & 0x7f800000u) == 0x7f800000u ||
        (e.y_comb & 0x7f800000u) == 0x7f800000u) {
      if (g_fail < 40)
        std::printf("FINITE MISMATCH [%s] a=%08x pipe=%08x comb=%08x\n",
                    e.tag, e.a, got, e.y_comb);
      ++g_fail;
    }
  }
  // Independent special-value oracle: neither implementation may silently
  // turn a NaN input into a finite value or infinity. Bit parity above still
  // checks their existing payload/sign behavior without inventing a new policy.
  const auto is_nan = [](uint32_t u) {
    return (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0;
  };
  if (is_nan(e.a)) {
    ++g_nan_checked;
    if (!is_nan(got) || !is_nan(e.y_comb)) {
      if (g_fail < 40)
        std::printf("NAN MISMATCH [%s] a=%08x pipe=%08x comb=%08x\n",
                    e.tag, e.a, got, e.y_comb);
      ++g_fail;
    }
  }
  if (e.fp16 && g_dump) std::fprintf(g_dump, "%08x %08x\n", e.a, got);
  envelope_check(e, got);
}

// Drive one input, then advance one cycle; check any output that becomes valid.
static void step(uint32_t a, const char* tag, bool fp16 = false) {
  g_dut->valid_in = 1;
  g_dut->a = a;
  g_dut->eval();  // settle combinational y_comb for THIS a
  // With C edges already completed, this input enters stage0 on edge C+1
  // and exits stage32 on edge C+33: 33 captures, not 33 *additional* edges.
  g_inflight.push_back({a, g_dut->y_comb, tag, g_cycle + LATENCY, fp16});
  ++g_inputs;
  tick();
  collect("");
}

// Drive invalid input with unrelated garbage. Older valid inputs can still
// produce outputs now; this bubble must appear at the output 33 captures later.
static void bubble(uint32_t garbage) {
  g_dut->valid_in = 0;
  g_dut->a = garbage;
  g_dut->eval();
  tick();
  collect("(bubble)");
}

// A bounded drain catches missing outputs without hanging and checks an extra
// full latency of invalid output after all pending results must have emerged.
static void drain() {
  for (uint64_t i = 0; i < 2 * LATENCY; ++i) bubble(0x7fc00000u);
  if (!g_inflight.empty()) {
    std::printf("DRAIN MISMATCH: %zu expected results remain\n", g_inflight.size());
    ++g_fail;
  }
  if (g_checked != g_inputs) {
    std::printf("COUNT MISMATCH: presented=%ld checked=%ld\n", g_inputs, g_checked);
    ++g_fail;
  }
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    if (std::strcmp(argv[i], "--dump-fp16") == 0 && i + 1 < argc) {
      g_dump = std::fopen(argv[++i], "w");
      if (!g_dump) { std::printf("FAIL: cannot open %s\n", argv[i]); return 1; }
    }
  }
  const long DIV = quick ? 20 : 1;

  g_dut = new Vfp32_gelu_p33_tb;

  // Reset.
  g_dut->rst_n = 0; g_dut->valid_in = 0; g_dut->a = 0; g_dut->clk = 0;
  g_dut->eval();
  for (int i = 0; i < 4; ++i) tick();
  g_dut->rst_n = 1; g_dut->eval();

  // --- Directed edge cases -------------------------------------------------
  // Include the retained GPT-2 failure and neighbors. Large positive finite
  // activations are legal and occur in the trained model; they must saturate
  // the ratio to1, never generate NaN from an overflowing exponential.
  std::vector<uint32_t> directed = {
    0x00000000u,                 // +0
    0x80000000u,                 // -0
    0x3F800000u,                 // 1.0
    0xBF800000u,                 // -1.0
    0x40000000u,                 // 2.0
    0xC0000000u,                 // -2.0
    0x40A00000u,                 // 5.0
    0xC0A00000u,                 // -5.0
    0x41200000u,                 // 10.0  (just under the exp-overflow knee)
    0xC1200000u,                 // -10.0
    0x412AAAABu,                 // ~10.67 (past the exp-overflow knee)
    0x412DE000u,                 // 10.8671875, captured PC3994/column588
    0x41400000u,                 // 12.0  (past it: exp->inf)
    0xC1400000u,                 // -12.0
    0x42000000u,                 // 32.0
    0xC2000000u,                 // -32.0
    0x477FE000u,                 // 65504 = fp16 max
    0xC77FE000u,                 // -65504
    0x7F800000u,                 // +inf
    0xFF800000u,                 // -inf
    0x7FC00000u,                 // qNaN
    0x7FA00000u,                 // sNaN
    0x3DCCCCCDu,                 // 0.1
    0xBDCCCCCDu,                 // -0.1
    0x38D1B717u,                 // 1e-4
    0xB8D1B717u,                 // -1e-4
    0x00000001u,                 // smallest subnormal
    0x80000001u,                 // -smallest subnormal
    0x007FFFFFu,                 // largest subnormal
    0x33800000u,                 // ~5.96e-8
    0x40490FDBu,                 // pi
    0xC0490FDBu,                 // -pi
  };
  for (uint32_t a : directed) step(a, "directed");

  // Exhaust every FP16 value in the positive saturation tail (and its negative
  // partner), including bubble transitions across the former overflow knee.
  for (uint32_t h = 0x4900u; h <= 0x7bffu; ++h) {
    const uint32_t a = (((h >> 10) + 112u) << 23) | ((h & 0x3ffu) << 13);
    step(a, "fp16-tail+");
    if ((h & 31u) == 0) bubble(0x7fc00000u);
    step(a | 0x80000000u, "fp16-tail-");
  }

  std::mt19937 rng(0x6E1Bu);

  // Raw generator words -> stimulus, by exact arithmetic only. One word per
  // sample, as before, so the generator stream stays aligned across phases.
  //   bits32()               : the 32-bit word itself
  //   fixed(lo, span, frac)  : (lo + floor(word * span / 2^32)) * 2^-frac, i.e.
  //                            uniform on a 2^-frac grid; |lo + ...| <= 2^24, so
  //                            int -> float and the power-of-two scaling are exact
  auto bits32 = [&]() -> uint32_t { return static_cast<uint32_t>(rng()); };
  auto fixed = [&](int32_t lo, uint32_t span, int frac) -> float {
    const uint64_t r = bits32();
    const int32_t n = lo + static_cast<int32_t>((r * span) >> 32);
    return std::ldexp(static_cast<float>(n), -frac);
  };
  auto band30 = [&]() -> float { return fixed(-30 * (1 << 19), 60u << 19, 19); };  // [-30, 30), grid 2^-19

  // --- Randomized: the live activation band (fp16 GELU inputs) -------------
  for (long i = 0; i < 3000000 / DIV; ++i) step(f2bits(band30()), "rand-band");
  // --- Randomized: dense around the exp-overflow knee and around 0 ---------
  for (long i = 0; i < 500000 / DIV; ++i) {
    float x = fixed(19 << 19, 2u << 20, 20);        // [9.5, 11.5): every float in the range
    step(f2bits(x),  "knee+");
    step(f2bits(-x), "knee-");
  }
  for (long i = 0; i < 1000000 / DIV; ++i)
    step(f2bits(fixed(-(1 << 24), 1u << 25, 24)), "rand-near0");   // [-1, 1), grid 2^-24
  // --- Randomized: full 32-bit bit patterns (specials, huge, subnormal) ----
  for (long i = 0; i < 3000000 / DIV; ++i) step(bits32(), "rand-bits");
  // --- Randomized WITH BUBBLES: the delay-line alignment gate --------------
  // Mixed valid/invalid with garbage on `a` during the gaps, including runs of
  // gaps longer than LATENCY so the pipe fully empties and refills.
  for (long i = 0; i < 500000 / DIV; ++i) {
    step(f2bits(band30()), "bubbled");
    const int gap = static_cast<int>((static_cast<uint64_t>(bits32()) * 41u) >> 32);   // 0..40
    for (int g = 0; g < gap; ++g) bubble(bits32());
  }

  drain();

  // Counters of the original stream (directed + FP16 tail + the five random
  // phases), before the envelope-only phases add to them.
  const long legacy_checked = g_checked;
  std::printf("legacy stream: checked=%ld; positive-tail checks=%ld; finite-input checks=%ld; "
              "33-stage valid checks=%ld; NaN-input checks=%ld\n",
              g_checked, g_tail_checked, g_finite_checked, g_valid_checked, g_nan_checked);

  // ======================= envelope phases (deterministic) ==================
  // G1: every FP16 value — the complete input space of the GELU op in the chip.
  for (uint32_t h = 0; h <= 0xFFFFu; ++h) step(fp16_code_to_fp32_bits(h), "fp16-all", true);
  // G2: dense value sweep x = n * 2^-14 over [-11, 10.5] (all regimes of the
  //     formula: -0 below ~-10.68, subnormal results to ~-10.1, x itself from 10).
  for (long n = -11 * 16384; n <= 172032; n += DIV)
    step(f2bits(std::ldexp(static_cast<float>(n), -14)), "sweep");
  // G3: bit-pattern sweeps (full-width mantissas), both signs:
  //     2^-10 <= |x| < 11 every 509th float; smaller and larger every 40009th.
  for (uint64_t b = 0x3A800000u; b < 0x41300000u; b += 509u * static_cast<uint64_t>(DIV)) {
    step(static_cast<uint32_t>(b), "bits+");
    step(static_cast<uint32_t>(b) | 0x80000000u, "bits-");
  }
  for (uint64_t b = 0; b < 0x3A800000u; b += 40009u * static_cast<uint64_t>(DIV)) {
    step(static_cast<uint32_t>(b), "bits-small+");
    step(static_cast<uint32_t>(b) | 0x80000000u, "bits-small-");
  }
  for (uint64_t b = 0x41300000u; b < 0x7F800000u; b += 40009u * static_cast<uint64_t>(DIV)) {
    step(static_cast<uint32_t>(b), "bits-large+");
    step(static_cast<uint32_t>(b) | 0x80000000u, "bits-large-");
  }

  drain();
  if (g_dump) std::fclose(g_dump);
  const long envelope_inputs = g_checked - legacy_checked;

  std::printf("fp32_gelu_p33 bit-exact gate: checked=%ld  fails=%d\n",
              g_checked, g_fail);
  std::printf("  legacy stream=%ld  envelope phases=%ld\n", legacy_checked, envelope_inputs);
  std::printf("independent positive-tail checks=%ld; finite-input checks=%ld\n",
              g_tail_checked, g_finite_checked);
  std::printf("exact 33-stage valid checks=%ld; independent NaN-input checks=%ld\n",
              g_valid_checked, g_nan_checked);

  std::printf("accuracy envelope vs binary64 golden tanh formula: finite inputs=%ld\n", g_env_finite);
  std::printf("  %-11s %9s %12s %10s %13s %10s | %9s %12s %10s | bounds: ULP, rel, x2^-149\n",
              "band of x", "normal", "max ULP", "at a", "max rel", "at a", "tiny", "max x2^-149", "at a");
  long measured = 0;
  for (int i = 0; i < NBANDS; ++i) {
    const BandStat& b = g_band[i];
    char name[32];
    if (i == 0)               std::snprintf(name, sizeof name, "x < -11");
    else if (i == NBANDS - 1) std::snprintf(name, sizeof name, "x >= 10");
    else                      std::snprintf(name, sizeof name, "[%d, %d)", i - 12, i - 11);
    std::printf("  %-11s %9ld %12.6f   %08x %13.6e   %08x | %9ld %12.6f   %08x | %.3f, %.4e, %.3f\n",
                name, b.n_normal, b.max_ulp, b.arg_ulp, b.max_rel, b.arg_rel,
                b.n_tiny, b.max_tiny, b.arg_tiny, GELU_ENV[i].ulp, GELU_ENV[i].rel, GELU_ENV[i].tiny);
    measured += b.n_normal + b.n_tiny;
  }
  std::printf("  FP16 view (all %ld finite FP16 inputs): code distance round16(RTL) vs round16(reference): "
              "0:%ld 1:%ld 2:%ld 3:%ld >=4:%ld  max=%ld at a=%08x (bound %ld)\n",
              g_h_finite, g_h_hist[0], g_h_hist[1], g_h_hist[2], g_h_hist[3], g_h_hist[4],
              g_h_max, g_h_arg, GELU_ENV_FP16_MAX_CODE_DISTANCE);
  std::printf("  reference self-check (literal tanh form vs stable form, z >= -4): checked=%ld  max rel diff=%.3e  bad=%ld\n",
              g_ref_cross, g_ref_cross_max, g_ref_cross_bad);
  std::printf("  envelope violations=%ld  sign mismatches=%ld  -Inf inputs=%ld (not NaN: %ld)\n",
              g_env_violations, g_env_sign_bad, g_env_neginf, g_env_neginf_bad);
  delete g_dut;

  bool ok = (g_fail == 0);
  if (g_env_violations != 0 || g_env_sign_bad != 0 || g_env_neginf_bad != 0) {
    std::printf("FAIL: accuracy envelope violated\n");
    ok = false;
  }
  if (g_ref_cross_bad != 0 || f2bits(static_cast<float>(GELU_K)) != 0x3F4C422Au) {
    std::printf("FAIL: the host reference is inconsistent with itself\n");
    ok = false;
  }
  // Deterministic stimulus => exact totals. The gate must not be able to pass
  // having lost a phase, or with the envelope having measured nothing.
  const long EXPECTED_LEGACY   = quick ? 451144 : 8526144;
  const long EXPECTED_ENVELOPE = quick ? 110261 : 959973;
  if (legacy_checked != EXPECTED_LEGACY || envelope_inputs != EXPECTED_ENVELOPE ||
      measured != g_env_finite ||
      g_env_finite + g_nan_checked + g_env_neginf + g_env_posinf != g_checked ||
      g_h_finite != 63488 || g_ref_cross == 0 || g_env_neginf == 0) {
    std::printf("FAIL: check counts are off (legacy=%ld envelope=%ld finite=%ld measured=%ld fp16=%ld)\n",
                legacy_checked, envelope_inputs, g_env_finite, measured, g_h_finite);
    ok = false;
  }
  if (!ok) { std::printf("FAIL\n"); return 1; }
  std::printf("PASS (byte-identical to combinational fp32_gelu_new; inside the frozen accuracy envelope)\n");
  return 0;
}
