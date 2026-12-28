// Verilator tests for the Stage D SFU engine.

#include "Vtaccel_top.h"
#include "Vtaccel_top___024root.h"
#include "verilated.h"
#include "include/testbench.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "test_runner.h"

using tbutil::SimHarness;
using tbutil::sram_write_row;
using tbutil::sram_read_row;
using tbutil::sram_write_bytes;
using tbutil::sram_read_bytes;
using tbutil::pack_i32_le;
using tbutil::pack_u16_le;
constexpr int BUF_ABUF_ID  = tbutil::BUF_ABUF_ID;
constexpr int BUF_WBUF_ID  = tbutil::BUF_WBUF_ID;
constexpr int BUF_ACCUM_ID = tbutil::BUF_ACCUM_ID;

static std::vector<uint8_t> read_binary_file(const char* name, const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        std::string msg = "could not open " + path;
        TEST_FAIL(name, msg.c_str());
    }
    return std::vector<uint8_t>(
        std::istreambuf_iterator<char>(stream),
        std::istreambuf_iterator<char>());
}

static void expect_equal_bytes(const char* name,
                               const std::vector<uint8_t>& got,
                               const std::vector<uint8_t>& exp) {
    if (got.size() != exp.size())
        TEST_FAIL(name, "length mismatch");
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != exp[i]) {
            std::fprintf(stderr, "%s mismatch at byte %zu: got=%d exp=%d\n",
                         name, i, int(got[i]), int(exp[i]));
            TEST_FAIL(name, "byte mismatch");
        }
    }
}


// Geometry constants shared by the gen-2 fixture tests below.
static constexpr int G2_M = 16;
static constexpr int G2_N = 64;
static constexpr int G2_S1 = 0;
static constexpr int G2_S2 = 512;
static constexpr int G2_DST = 1024;
static constexpr int G2_OUT_BYTES = G2_M * G2_N * 2;   // FP16 dst tile

// FP16-ULP conformance check (isa_generation_freeze.md §7): exact byte-match
// is the target; the accepted band is |ulp| <= max_ulp for finite same-sign
// values; NaN/Inf must match exactly. Prints the observed max ULP + count.
// Used by every test_g2_* test below.
static void expect_fp16_ulp(const char* name,
                            const std::vector<uint8_t>& got,
                            const std::vector<uint8_t>& exp,
                            int max_ulp) {
    if (got.size() != exp.size()) TEST_FAIL(name, "length mismatch");
    if (std::getenv("RTL_G2_DUMP")) {
        std::string p = std::string("/tmp/") + name + "_got.raw";
        FILE* f = std::fopen(p.c_str(), "wb");
        if (f) { std::fwrite(got.data(), 1, got.size(), f); std::fclose(f); }
    }
    auto ord = [](uint16_t h) -> int {
        int mag = int(h & 0x7FFF);
        return (h & 0x8000) ? -mag : mag;
    };
    int gmax = 0, nbad = 0; size_t gmax_i = 0;
    for (size_t i = 0; i + 1 < got.size(); i += 2) {
        uint16_t a = uint16_t(got[i]) | (uint16_t(got[i + 1]) << 8);
        uint16_t b = uint16_t(exp[i]) | (uint16_t(exp[i + 1]) << 8);
        if (a == b) continue;
        bool a_special = ((a & 0x7C00) == 0x7C00);
        bool b_special = ((b & 0x7C00) == 0x7C00);
        if (a_special || b_special) {           // NaN/Inf: exact only
            nbad++; gmax = 0x7fff; gmax_i = i;
            continue;
        }
        int u = ord(a) - ord(b); if (u < 0) u = -u;
        if (u > gmax) { gmax = u; gmax_i = i; }   // true max over ALL mismatches
        if (u > max_ulp) nbad++;
    }
    std::fprintf(stderr,
        "[%s] fp16-ulp: %d elem(s) over band (max_ulp=%d); TRUE max=%d ULP "
        "@byte %zu\n", name, nbad, max_ulp, gmax, gmax_i);
    if (nbad != 0) TEST_FAIL(name, "fp16-ulp band exceeded");
}

static void test_g2_vadd_fp32() {
    const char* name = "g2_vadd_fp32";
    const std::string d = "fixtures/gen2/vadd_fp32/std";
    const int band = 0;   // non-transcendental: bit-exact (freeze §7)
    auto s1 = read_binary_file(name, d + "/input_src1.raw");
    auto s2 = read_binary_file(name, d + "/input_src2.raw");
    auto expected = read_binary_file(name, d + "/expected_out.raw");
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, s1);
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S2) * 16, s2);
    s.load({
        insn::CONFIG_TILE(1, 4, 1),
        insn::R_TYPE(0x19, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, G2_S2,
                     BUF_ABUF_ID, G2_DST, 0, 1),
        insn::SYNC(0b100),
        insn::HALT(),
    });
    s.run(250000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID,
                               size_t(G2_DST) * 16, G2_OUT_BYTES);
    expect_fp16_ulp(name, got, expected, band);   // freeze §7 per-op band
    TEST_PASS(name);
}

static void test_g2_layernorm_fp32() {
    const char* name = "g2_layernorm_fp32";
    const std::string d = "fixtures/gen2/layernorm_fp32/std";
    const int band = 0;   // non-transcendental: bit-exact (freeze §7)
    auto s1 = read_binary_file(name, d + "/input_src1.raw");
    auto gb = read_binary_file(name, d + "/input_src2.raw");  // 2N fp16
    auto expected = read_binary_file(name, d + "/expected_out.raw");
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, s1);
    sram_write_bytes(s.dut.get(), BUF_WBUF_ID, size_t(G2_S2) * 16, gb);
    s.load({
        insn::CONFIG_TILE(1, 4, 1),
        insn::R_TYPE(0x1A, BUF_ABUF_ID, G2_S1, BUF_WBUF_ID, G2_S2,
                     BUF_ABUF_ID, G2_DST, 0, 1),
        insn::SYNC(0b100),
        insn::HALT(),
    });
    s.run(250000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID,
                               size_t(G2_DST) * 16, G2_OUT_BYTES);
    expect_fp16_ulp(name, got, expected, band);   // freeze §7 per-op band
    TEST_PASS(name);
}

// Dedicated quality gate: independent NumPy-generated vectors at every legal
// width, with raw byte equality (including signed zero), not a widened band.
static void test_layernorm_vectors(const std::string& path) {
    const char* name = "layernorm_vectors";
    auto data = read_binary_file(name, path);
    size_t pos = 0;
    auto take = [&](size_t n) {
        if (pos + n > data.size()) TEST_FAIL(name, "truncated LN vectors");
        std::vector<uint8_t> bytes(data.begin() + pos, data.begin() + pos + n);
        pos += n;
        return bytes;
    };
    auto u32 = [&]() {
        auto b = take(4);
        return uint32_t(b[0]) | uint32_t(b[1]) << 8 |
               uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
    };
    auto magic = take(8);
    if (std::string(magic.begin(), magic.end()) != "LNPAIR01")
        TEST_FAIL(name, "bad LN vector magic");
    uint32_t count = u32();
    if (count < 512 || count > 513) TEST_FAIL(name, "incomplete LN width coverage");
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t n = u32(), name_bytes = u32();
        if (n < 16 || n > 1024 || n % 16 || name_bytes > 128)
            TEST_FAIL(name, "invalid LN vector geometry");
        auto text = take(name_bytes);
        std::string label(text.begin(), text.end());
        if ((i < 512 && n != 16 * (i / 8 + 1)) ||
            (i == 512 && (n != 768 || label != "captured_gpt2_block0_ln1_768")))
            TEST_FAIL(name, "missing legal LN width or invalid captured case");
        auto input = take(n * 2), gamma = take(n * 2), beta = take(n * 2);
        auto expected = take(n * 2);
        gamma.insert(gamma.end(), beta.begin(), beta.end());
        SimHarness s;
        sram_write_bytes(s.dut.get(), BUF_ABUF_ID, 0, input);
        sram_write_bytes(s.dut.get(), BUF_WBUF_ID, 0, gamma);
        s.load({
            // Exact one logical row, independently of the 16-row tile padding.
            insn::CONFIG_TILE(1, int(n / 16), 1) | (uint64_t(1) << 16),
            insn::R_TYPE(0x1A, BUF_ABUF_ID, 0, BUF_WBUF_ID, 0,
                         BUF_ABUF_ID, 4096, 0, 1),
            insn::SYNC(0b100), insn::HALT(),
        });
        s.run(100000);
        if (s.dut->fault) TEST_FAIL(label.c_str(), "unexpected LN fault");
        auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID, 4096 * 16, n * 2);
        expect_equal_bytes(label.c_str(), got, expected);
        TEST_PASS(label.c_str());
    }
    if (pos != data.size()) TEST_FAIL(name, "trailing LN vector bytes");
}

static void test_g2_gelu_fp32() {
    const char* name = "g2_gelu_fp32";
    const std::string d = "fixtures/gen2/gelu_fp32/std";
    const int band = 3;   // gelu_new: numpy-tanh vs libm-tanh (freeze §7)
    auto s1 = read_binary_file(name, d + "/input_src1.raw");
    auto expected = read_binary_file(name, d + "/expected_out.raw");
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, s1);
    s.load({
        insn::CONFIG_TILE(1, 4, 1),
        insn::R_TYPE(0x1B, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                     BUF_ABUF_ID, G2_DST, 0, 1),
        insn::SYNC(0b100),
        insn::HALT(),
    });
    s.run(250000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID,
                               size_t(G2_DST) * 16, G2_OUT_BYTES);
    expect_fp16_ulp(name, got, expected, band);   // freeze §7 per-op band
    TEST_PASS(name);
}

static void test_g2_gelu_saturated_tail() {
    const char* name = "g2_gelu_saturated_tail";
    // Frozen tanh-GELU is exactly x for these positive FP16 inputs, and -0
    // at FP16 storage precision for their negative partners. 0x496f is the
    // real trained-model input that previously produced an Inf/Inf NaN.
    const std::vector<uint16_t> positive = {
        0x4800, 0x48ff, 0x4900, 0x4901, 0x496e, 0x496f, 0x4970, 0x4a00,
        0x5000, 0x5400, 0x5800, 0x6000, 0x6800, 0x7000, 0x7800, 0x7bff};
    auto input = positive;
    auto expected = positive;
    for (auto x : positive) { input.push_back(x | 0x8000); expected.push_back(0x8000); }
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, 0, pack_u16_le(input));
    s.load({
        insn::CONFIG_TILE(1, 2, 1) | (uint64_t(1) << 16),
        insn::R_TYPE(0x1B, BUF_ABUF_ID, 0, BUF_ABUF_ID, 0, BUF_ABUF_ID, 1024, 0, 1),
        insn::SYNC(0b100), insn::HALT(),
    });
    s.run(100000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID, 1024 * 16, 64);
    expect_equal_bytes(name, got, pack_u16_le(expected));
    TEST_PASS(name);
}

static void test_g2_dequant_accum_fp32() {
    const char* name = "g2_dequant_accum_fp32";
    const int band = 0;   // non-transcendental: bit-exact (freeze §7)
    const std::string d = "fixtures/gen2/dequant_accum_fp32/std";
    auto s1 = read_binary_file(name, d + "/input_src1.raw");  // M*N int32
    auto sc = read_binary_file(name, d + "/input_src2.raw");  // N fp16
    auto expected = read_binary_file(name, d + "/expected_out.raw");
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ACCUM_ID, 0, s1);
    sram_write_bytes(s.dut.get(), BUF_WBUF_ID, size_t(G2_S2) * 16, sc);
    s.load({
        insn::CONFIG_TILE(1, 4, 1),
        insn::R_TYPE(0x17, BUF_ACCUM_ID, 0, BUF_WBUF_ID, G2_S2,
                     BUF_ABUF_ID, G2_DST, 0, 1),
        insn::SYNC(0b100),
        insn::HALT(),
    });
    s.run(250000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID,
                               size_t(G2_DST) * 16, G2_OUT_BYTES);
    expect_fp16_ulp(name, got, expected, band);   // freeze §7 per-op band
    TEST_PASS(name);
}

static void run_g2_quant(const char* name, const std::string& d) {
    auto s1 = read_binary_file(name, d + "/input_src1.raw");      // M*N fp16
    auto pre = read_binary_file(name, d + "/scale_regs_pre.raw"); // 16 fp16
    auto expected = read_binary_file(name, d + "/expected_out.raw"); // M*N i8
    uint16_t s3 = uint16_t(pre[6]) | (uint16_t(pre[7]) << 8);     // reg 3
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, s1);
    s.load({
        insn::SET_SCALE(3, s3),
        insn::CONFIG_TILE(1, 4, 1),
        insn::R_TYPE(0x18, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                     BUF_ABUF_ID, G2_DST, 3, 1),
        insn::SYNC(0b100),
        insn::HALT(),
    });
    s.run(250000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    // INT8 output: exact byte-match (one byte/elem, M*N bytes).
    auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID,
                               size_t(G2_DST) * 16, size_t(G2_M) * G2_N);
    expect_equal_bytes(name, got, expected);
    TEST_PASS(name);
}

static void test_g2_quant_fp32_int8() {
    run_g2_quant("g2_quant_fp32_int8_std",
                 "fixtures/gen2/quant_fp32_int8/std");
    run_g2_quant("g2_quant_fp32_int8_rhe",
                 "fixtures/gen2/quant_fp32_int8/round_half_even");
}

static void test_g2_masked_softmax_fp32() {
    const char* name = "g2_masked_softmax_fp32";
    const int band = 0;   // exp: measured BIT-EXACT on this fixture (§7)
    const std::string d = "fixtures/gen2/masked_softmax_fp32/std";
    auto s1 = read_binary_file(name, d + "/input_src1.raw");
    auto expected = read_binary_file(name, d + "/expected_out.raw");
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, s1);
    s.load({
        insn::CONFIG_TILE(1, 4, 1),
        insn::CONFIG_ATTN(0, 64, 1),   // qrb=0, valid_kv_len=64, mode!=0
        insn::R_TYPE(0x1D, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                     BUF_ABUF_ID, G2_DST, 0, 1),
        insn::SYNC(0b100),
        insn::HALT(),
    });
    s.run(250000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID,
                               size_t(G2_DST) * 16, G2_OUT_BYTES);
    expect_fp16_ulp(name, got, expected, band);   // freeze §7 per-op band
    TEST_PASS(name);
}

// Peek a scale register (register_file.scale_regs is verilator public).
static uint16_t scale_reg(SimHarness& s, int idx) {
    return s.dut->rootp->taccel_top__DOT__u_regfile__DOT__scale_regs[idx];
}

static void run_g2_max_abs_reduce(const char* name, const std::string& d) {
    auto s1 = read_binary_file(name, d + "/input_src1.raw");      // M*N fp16
    auto post = read_binary_file(name, d + "/scale_regs_post.raw"); // 16 fp16
    uint16_t exp5 = uint16_t(post[10]) | (uint16_t(post[11]) << 8); // reg 5
    uint16_t exp6 = uint16_t(post[12]) | (uint16_t(post[13]) << 8); // reg 6
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, s1);
    s.load({
        insn::CONFIG_TILE(1, 4, 1),
        insn::R_TYPE(0x1F, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                     BUF_ABUF_ID, 0, 5, 1),   // sreg=5 -> regs 5,6
        insn::SYNC(0b100),
        insn::HALT(),
    });
    s.run(250000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    uint16_t g5 = scale_reg(s, 5), g6 = scale_reg(s, 6);
    if (g5 != exp5 || g6 != exp6) {
        std::fprintf(stderr, "%s: reg5 got=%04x exp=%04x  reg6 got=%04x "
                     "exp=%04x\n", name, g5, exp5, g6, exp6);
        TEST_FAIL(name, "scale-reg writeback mismatch");
    }
    TEST_PASS(name);
}

static void test_g2_max_abs_reduce_fp32() {
    run_g2_max_abs_reduce("g2_max_abs_reduce_std",
                          "fixtures/gen2/max_abs_reduce_fp32/std");
    run_g2_max_abs_reduce("g2_max_abs_reduce_zero",
                          "fixtures/gen2/max_abs_reduce_fp32/all_zero");
}

static void test_g2_dequant_accum_fp32_scaled() {
    const char* name = "g2_dequant_accum_fp32_scaled";
    const int band = 0;   // non-transcendental: bit-exact (freeze §7)
    const std::string d = "fixtures/gen2/dequant_accum_fp32_scaled/std";
    auto s1 = read_binary_file(name, d + "/input_src1.raw");      // M*N i32
    auto s2 = read_binary_file(name, d + "/input_src2.raw");      // 2N fp16
    auto pre = read_binary_file(name, d + "/scale_regs_pre.raw"); // 16 fp16
    auto expected = read_binary_file(name, d + "/expected_out.raw");
    uint16_t a7 = uint16_t(pre[14]) | (uint16_t(pre[15]) << 8);   // reg 7 act
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ACCUM_ID, 0, s1);
    sram_write_bytes(s.dut.get(), BUF_WBUF_ID, size_t(G2_S2) * 16, s2);
    s.load({
        insn::SET_SCALE(7, a7),
        insn::CONFIG_TILE(1, 4, 1),
        insn::R_TYPE(0x1E, BUF_ACCUM_ID, 0, BUF_WBUF_ID, G2_S2,
                     BUF_ABUF_ID, G2_DST, 7, 1),
        insn::SYNC(0b100),
        insn::HALT(),
    });
    s.run(250000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID,
                               size_t(G2_DST) * 16, G2_OUT_BYTES);
    expect_fp16_ulp(name, got, expected, band);   // freeze §7 per-op band
    TEST_PASS(name);
}

// 0x1F write-back determinism + survival across a following op/SYNC:
// both 0x1F calls (same input, different sreg) write the SAME value, and
// the first result survives the second op. NOT a consumer-visibility test
// (no 0x18/0x1E reads the written scale here) — the real H2 chain
// (0x1F -> SYNC -> consumer reading that scale) is exercised by the
// end-to-end gate (P6) via the compiled bundle.
static void test_g2_scale_chain() {
    const char* name = "g2_scale_chain_1f_sync";
    const std::string d = "fixtures/gen2/max_abs_reduce_fp32/std";
    auto s1 = read_binary_file(name, d + "/input_src1.raw");
    auto post = read_binary_file(name, d + "/scale_regs_post.raw");
    uint16_t exp5 = uint16_t(post[10]) | (uint16_t(post[11]) << 8);
    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, s1);
    s.load({
        insn::CONFIG_TILE(1, 4, 1),
        insn::R_TYPE(0x1F, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                     BUF_ABUF_ID, 0, 5, 1),
        insn::SYNC(0b100),               // wait for 0x1F (SFU) to retire
        insn::R_TYPE(0x1F, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                     BUF_ABUF_ID, 0, 8, 1),   // 2nd 0x1F, different sreg
        insn::SYNC(0b100),
        insn::HALT(),
    });
    s.run(250000);
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    // First 0x1F's result must survive the second op; both write same val.
    if (scale_reg(s, 5) != exp5 || scale_reg(s, 8) != exp5)
        TEST_FAIL(name, "scale not visible across SYNC");
    // H1: the SFU-vs-SET_SCALE write-port overlap invariant must hold
    // (raised obs bit => toolchain serialization broken). Fail loudly.
    if (s.dut->rootp->taccel_top__DOT__obs_forbidden_overlap_violation_q)
        TEST_FAIL(name, "obs_forbidden_overlap_violation_q set");
    TEST_PASS(name);
}

// ===================================================================
// P6e / BUG1 reproducer. Mirrors head0_query's real flow: the FIRST
// gen-2 scale-writing chain 0x1F(MAX_ABS_REDUCE -> scale_regs[sreg]) ->
// SYNC(0b100) -> 0x18(QUANT, reads scale_regs[sreg]). The existing
// test_g2_scale_chain has NO consumer reading the scale between the
// SYNC and end-of-run, so it misses the first-instance scale-write ->
// consumer VISIBILITY race. Here chain1 is that first chain; chain2 is
// an IDENTICAL warm chain (different sreg) = in-binary known-exact
// contrast. Predicted-buggy: QUANT reads scale_regs reset 0.0 ->
// quantize_to_i8(out_scale==0.0)=0x00 -> int8 ALL ZERO. DIAGNOSTIC:
// never aborts the suite; prints a verdict.
static void bug1_build_X(std::vector<uint8_t>& x) {
    // 16x64 fp16, contiguous rows*cols*2, LE. Varied sign/magnitude with
    // one clear global max so scale=127/maxabs is well-defined and the
    // quantization is non-degenerate (full INT8 range used).
    x.assign(size_t(G2_M) * G2_N * 2, 0);
    for (int i = 0; i < G2_M; ++i)
        for (int j = 0; j < G2_N; ++j) {
            double v = (double(((i * 7 + j * 3) % 17) - 8)) * 0.05;
            if (i == 3 && j == 29) v = 1.75;          // unique max|.|
            int bits = sfu_fp32_to_fp16_bits(v);
            size_t o = (size_t(i) * G2_N + j) * 2;
            x[o] = uint8_t(bits & 0xFF);
            x[o + 1] = uint8_t((bits >> 8) & 0xFF);
        }
}

static void test_bug1_scale_visibility_diagnostic() {
    const char* name = "bug1_first_scale_write_visibility_DIAG";
    const int GD = 160, D1 = 400, D2 = 520;   // ABUF unit offsets
    const size_t I8 = size_t(G2_M) * G2_N;    // int8 bytes per chain
    std::vector<uint8_t> X;
    bug1_build_X(X);

    auto run_variant = [&](bool with_prefix, const char* tag) {
        SimHarness s;
        sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, X);
        std::vector<uint64_t> prog;
        if (with_prefix) {
            // A prior SFU op completing via SYNC(0b100) before the first
            // scale-write 0x1F (mirrors ln1 LAYERNORM before head0_query's
            // 0x1F). GELU (0x1B) has no src2; sreg 8 = unused.
            prog.push_back(insn::CONFIG_TILE(1, 4, 1));
            prog.push_back(insn::R_TYPE(0x1B, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID,
                                        0, BUF_ABUF_ID, GD, 8, 1));
            prog.push_back(insn::SYNC(0b100));
        }
        // chain1: FIRST scale-writing chain (sreg 0 -> regs 0,1).
        prog.push_back(insn::CONFIG_TILE(1, 4, 1));
        prog.push_back(insn::R_TYPE(0x1F, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                                    BUF_ABUF_ID, 0, 0, 1));
        prog.push_back(insn::SYNC(0b100));
        prog.push_back(insn::R_TYPE(0x18, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                                    BUF_ABUF_ID, D1, 0, 1));
        prog.push_back(insn::SYNC(0b100));
        // chain2: IDENTICAL, warm (sreg 4 -> regs 4,5) = known-exact ref.
        prog.push_back(insn::CONFIG_TILE(1, 4, 1));
        prog.push_back(insn::R_TYPE(0x1F, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                                    BUF_ABUF_ID, 0, 4, 1));
        prog.push_back(insn::SYNC(0b100));
        prog.push_back(insn::R_TYPE(0x18, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                                    BUF_ABUF_ID, D2, 4, 1));
        prog.push_back(insn::SYNC(0b100));
        prog.push_back(insn::HALT());
        s.load(prog);
        s.run(300000);
        if (s.dut->fault) { std::printf("DIAG %s: FAULT\n", tag); return; }

        auto c1 = sram_read_bytes(s.dut.get(), BUF_ABUF_ID, size_t(D1) * 16, I8);
        auto c2 = sram_read_bytes(s.dut.get(), BUF_ABUF_ID, size_t(D2) * 16, I8);
        bool c1_zero = std::all_of(c1.begin(), c1.end(),
                                   [](uint8_t b) { return b == 0; });
        bool c2_zero = std::all_of(c2.begin(), c2.end(),
                                   [](uint8_t b) { return b == 0; });
        bool c1_eq_c2 = (c1 == c2);
        uint16_t r0 = scale_reg(s, 0), r1 = scale_reg(s, 1);
        uint16_t r4 = scale_reg(s, 4), r5 = scale_reg(s, 5);
        bool regs_landed = (r0 == r4) && (r1 == r5) && (r0 != 0);
        int nz1 = 0;
        for (auto b : c1) if (b) ++nz1;
        std::printf("DIAG %s: chain1_zero=%d chain2_zero=%d chain1==chain2=%d "
                    "nz1=%d/%zu  sreg[0,1]=%04x,%04x [4,5]=%04x,%04x "
                    "regs_landed=%d\n", tag, c1_zero, c2_zero, c1_eq_c2,
                    nz1, I8, r0, r1, r4, r5, regs_landed);
        if (!regs_landed || c2_zero)
            std::printf("DIAG %s VERDICT: INSTRUMENT INVALID (warm chain/"
                        "regs not sane) — inconclusive\n", tag);
        else if (c1_zero && !c1_eq_c2)
            std::printf("DIAG %s VERDICT: BUG1 REPRODUCED — first scale-write "
                        "NOT visible to first consumer (chain1 int8 all-zero "
                        "== predicted scale=0.0; chain2 warm correct)\n", tag);
        else if (c1_eq_c2)
            std::printf("DIAG %s VERDICT: not reproduced with this prefix "
                        "(chain1 == warm chain2)\n", tag);
        else
            std::printf("DIAG %s VERDICT: chain1 wrong DIFFERENTLY (not the "
                        "predicted all-zero) — investigate, do NOT patch\n",
                        tag);
    };

    run_variant(false, "A_pure_cold");
    run_variant(true, "B_prefix(GELU+SYNC then first 0x1F)");
    (void)name;
}

// P6e/BUG1 FULL-CHAIN reproducer: head0_query's real op sequence
// 0x1F(s)->SYNC->0x18(s)->SYNC->MATMUL(flags=0)->SYNC->0x1E(s+1) with
// PRELOADED buffers (no DMA). chain1 = FIRST (cold); chain2 = identical
// warm (s=4/5, separate ACCUM region) = in-binary known-exact contrast.
// Captures int8 / ACCUM / 0x1E-out for both; first differing stage
// localizes the first-instance bug. 0x1E reads scale_regs[s+1] = the
// 0x1F PHASE-1 write (committed 1 cyc after phase-0, untested by the
// 0x18-only repro). Predicted-buggy if phase-1 not visible: 0x1E =
// pc*0.0*ACCUM + bias = the preloaded bias vector, bit-exact. DIAGNOSTIC.
static void test_bug1_full_chain_diagnostic() {
    const char* name = "bug1_full_chain_DIAG";
    const int X1 = 0;                 // X fp16 16x64  (units; 128u)
    const int I1 = 160, I2 = 240;     // int8 16x64    (64u each)
    const int Q1 = 340, Q2 = 480;     // 0x1E out fp16 (128u each)
    const int WB = 0;                 // WBUF weight 64x64 i8 (256u)
    const int PCB = 300;              // WBUF 2N=128 fp16 (pc||bias) (16u)
    const int AC1 = 0, AC2 = 256;     // ACCUM dst units (4096B apart)
    const size_t I8 = size_t(G2_M) * G2_N;        // 1024
    const size_t OB = size_t(G2_M) * G2_N * 2;    // 0x1E out bytes 2048
    const size_t ACB = size_t(G2_M) * G2_N * 4;   // ACCUM bytes 4096

    std::vector<uint8_t> X;
    bug1_build_X(X);                              // 16x64 fp16

    // Weight 64x64 int8 (K=64,N=64), deterministic.
    std::vector<uint8_t> W(64 * 64);
    for (int k = 0; k < 64; ++k)
        for (int j = 0; j < 64; ++j)
            W[k * 64 + j] = uint8_t(int8_t(((k * 5 + j * 3) % 13) - 6));
    // src2 for 0x1E: 2N FP16 = [N pc-scale | N bias]. pc=1/128 (clean
    // pow2); bias = distinctive ramp so predicted-buggy (==bias) is
    // unambiguous and won't coincide with the real dequant.
    std::vector<uint8_t> PCBv(2 * 64 * 2);
    for (int j = 0; j < 64; ++j) {
        int pc = sfu_fp32_to_fp16_bits(1.0 / 128.0);
        int bs = sfu_fp32_to_fp16_bits(-2.0 + 0.05 * j);
        PCBv[j * 2] = pc & 0xFF;            PCBv[j * 2 + 1] = (pc >> 8) & 0xFF;
        PCBv[(64 + j) * 2] = bs & 0xFF;     PCBv[(64 + j) * 2 + 1] = (bs >> 8) & 0xFF;
    }

    SimHarness s;
    sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(X1) * 16, X);
    sram_write_bytes(s.dut.get(), BUF_WBUF_ID, size_t(WB) * 16, W);
    sram_write_bytes(s.dut.get(), BUF_WBUF_ID, size_t(PCB) * 16, PCBv);

    auto chain = [&](int si, int i8dst, int acdst, int qdst) {
        return std::vector<uint64_t>{
            insn::CONFIG_TILE(1, 4, 1),
            insn::R_TYPE(0x1F, BUF_ABUF_ID, X1, BUF_ABUF_ID, 0,
                         BUF_ABUF_ID, 0, si, 1),
            insn::SYNC(0b100),
            insn::R_TYPE(0x18, BUF_ABUF_ID, X1, BUF_ABUF_ID, 0,
                         BUF_ABUF_ID, i8dst, si, 1),
            insn::SYNC(0b100),
            insn::CONFIG_TILE(1, 4, 4),
            insn::MATMUL(BUF_ABUF_ID, i8dst, BUF_WBUF_ID, WB,
                         BUF_ACCUM_ID, acdst, 0, 0),
            insn::SYNC(0b010),
            insn::CONFIG_TILE(1, 4, 1),
            insn::R_TYPE(0x1E, BUF_ACCUM_ID, acdst, BUF_WBUF_ID, PCB,
                         BUF_ABUF_ID, qdst, si + 1, 1),
            insn::SYNC(0b100),
        };
    };
    std::vector<uint64_t> prog;
    for (auto v : chain(0, I1, AC1, Q1)) prog.push_back(v);   // chain1 cold
    for (auto v : chain(4, I2, AC2, Q2)) prog.push_back(v);   // chain2 warm
    prog.push_back(insn::HALT());
    s.load(prog);
    s.run(400000);
    if (s.dut->fault) { std::printf("DIAG %s: FAULT\n", name); return; }

    auto i1 = sram_read_bytes(s.dut.get(), BUF_ABUF_ID, size_t(I1) * 16, I8);
    auto i2 = sram_read_bytes(s.dut.get(), BUF_ABUF_ID, size_t(I2) * 16, I8);
    auto a1 = sram_read_bytes(s.dut.get(), BUF_ACCUM_ID, size_t(AC1) * 16, ACB);
    auto a2 = sram_read_bytes(s.dut.get(), BUF_ACCUM_ID, size_t(AC2) * 16, ACB);
    auto q1 = sram_read_bytes(s.dut.get(), BUF_ABUF_ID, size_t(Q1) * 16, OB);
    auto q2 = sram_read_bytes(s.dut.get(), BUF_ABUF_ID, size_t(Q2) * 16, OB);
    bool i_eq = (i1 == i2), a_eq = (a1 == a2), q_eq = (q1 == q2);
    // predicted-buggy: chain1 0x1E == bias broadcast (every 64-col row ==
    // PCBv bias half). Compare row0 of q1 to the bias fp16 vector.
    std::vector<uint8_t> bias_row(PCBv.begin() + 64 * 2, PCBv.end());
    std::vector<uint8_t> q1_row0(q1.begin(), q1.begin() + 128);
    bool q1_is_bias = (q1_row0 == bias_row);
    uint16_t r0 = scale_reg(s, 0), r1 = scale_reg(s, 1);
    uint16_t r4 = scale_reg(s, 4), r5 = scale_reg(s, 5);
    bool regs_ok = (r0 == r4) && (r1 == r5) && (r0 != 0) && (r1 != 0);

    std::printf("DIAG %s: int8_eq=%d ACCUM_eq=%d dequant_eq=%d  "
                "chain1_0x1E==bias=%d  sreg[0,1]=%04x,%04x [4,5]=%04x,%04x "
                "regs_ok=%d\n", name, i_eq, a_eq, q_eq, q1_is_bias,
                r0, r1, r4, r5, regs_ok);
    if (!regs_ok)
        std::printf("DIAG %s VERDICT: INSTRUMENT INVALID (scale regs not "
                    "sane/equal) — inconclusive\n", name);
    else if (i_eq && a_eq && q_eq)
        std::printf("DIAG %s VERDICT: NOT reproduced in fresh-sim full chain "
                    "(all 3 stages chain1==chain2) — BUG1 needs full bundle "
                    "context; DEFER (do NOT patch)\n", name);
    else if (i_eq && a_eq && !q_eq)
        std::printf("DIAG %s VERDICT: localized to 0x1E / sreg+1 phase-1 "
                    "visibility (int8+ACCUM match, dequant differs)%s\n",
                    name, q1_is_bias
                    ? " — chain1==bias, predicted-buggy shape EXACT: ROOT LOCKED"
                    : " — but chain1 != bias: wrong DIFFERENTLY, investigate");
    else if (i_eq && !a_eq)
        std::printf("DIAG %s VERDICT: localized to first-MATMUL cold-start "
                    "(int8 match, ACCUM differs) — investigate that path\n",
                    name);
    else
        std::printf("DIAG %s VERDICT: int8 already differs (0x18/phase-0) — "
                    "contradicts prior repro; investigate, do NOT patch\n",
                    name);
}

// ---------------------------------------------------------------------------
// --vectors FILE: generated multi-shape vectors for every legal gen-2 SFU
// opcode (0x17-0x1F minus the illegal 0x1C).  gen_sfu_vectors.py builds the
// file from the frozen golden simulator; each case carries its own program
// words, SRAM pre-loads and expected regions, so this bench computes nothing:
// it loads, runs, and compares.
//
// Comparison policy (stored per check in the file, printed in the summary):
//   ceiling == 0  raw bit equality (signed zero and NaN/Inf encodings too).
//                 Every op except the two transcendental ones is always here.
//   ceiling  > 0  GELU: the full FP16-ULP histogram is printed together with
//                 the count over the frozen policy band, and the case fails
//                 above the ceiling.  Non-finite encodings and signed zeros
//                 must still match exactly.
//   masked softmax (its own check kind): the file carries no numeric
//                 tolerance.  --softmax-mode report (default) prints the ULP
//                 distances of the visible-key elements and never fails on
//                 them; --softmax-mode ceiling=N fails above N ULP.  In both
//                 modes masked positions (0x0000 in the golden mask image of
//                 the record), tiles the generator flags exact by
//                 construction, non-finite encodings, signed zeros and the
//                 guard rows are compared bit-exactly.
// A malformed, truncated or empty file, a file that does not cover all eight
// opcodes, a timeout, a fault and any mismatch all exit non-zero.
// ---------------------------------------------------------------------------
namespace sfuvec {

constexpr uint32_t CHK_FP16 = 1, CHK_I8 = 2, CHK_RAW = 3, CHK_SREG = 4, CHK_SMAX = 5;
constexpr size_t BUF_BYTES[3] = {128 * 1024, 256 * 1024, 64 * 1024};
static const char* const BUF_NAME[3] = {"ABUF", "WBUF", "ACCUM"};
// The opcodes that must each be exercised by at least one case.
constexpr uint32_t REQUIRED_OPS[8] = {0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1D, 0x1E, 0x1F};

struct Preload {
    uint32_t buf = 0, off = 0;
    std::vector<uint8_t> data;
};

struct Check {
    uint32_t kind = 0, buf = 0, off = 0, cols = 0, band = 0, ceiling = 0;
    bool exact = false;                // CHK_SMAX: tile is exact by construction
    std::vector<uint8_t> exp;
    std::vector<uint8_t> mask;         // CHK_SMAX: golden all-equal-keys image
};

struct Case {
    uint32_t opcode = 0, M = 0, N = 0, seed = 0, timeout = 0;
    std::string op, cls, label;
    std::vector<uint64_t> prog;
    std::vector<Preload> pre;
    std::vector<Check> chk;
};

struct Reader {
    const std::vector<uint8_t>& d;
    size_t pos = 0;
    explicit Reader(const std::vector<uint8_t>& data) : d(data) {}
    void need(size_t n) const {
        if (n > d.size() - pos) throw std::runtime_error("truncated file");
    }
    uint32_t u32() {
        need(4);
        uint32_t v = uint32_t(d[pos]) | (uint32_t(d[pos + 1]) << 8) |
                     (uint32_t(d[pos + 2]) << 16) | (uint32_t(d[pos + 3]) << 24);
        pos += 4;
        return v;
    }
    uint64_t u64() {
        uint64_t lo = u32();
        uint64_t hi = u32();
        return lo | (hi << 32);
    }
    std::string str() {
        need(2);
        size_t n = size_t(d[pos]) | (size_t(d[pos + 1]) << 8);
        pos += 2;
        need(n);
        std::string out(d.begin() + long(pos), d.begin() + long(pos + n));
        pos += n;
        return out;
    }
    std::vector<uint8_t> bytes(size_t n) {
        need(n);
        std::vector<uint8_t> out(d.begin() + long(pos), d.begin() + long(pos + n));
        pos += n;
        return out;
    }
};

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static void check_region(uint32_t buf, uint32_t off, uint32_t nbytes) {
    require(buf < 3, "buffer id out of range");
    require(nbytes > 0, "empty region");
    require(size_t(off) <= BUF_BYTES[buf] && size_t(nbytes) <= BUF_BYTES[buf] - off,
            "region outside its buffer");
}

// Parse and validate the whole file before anything is simulated.
static std::vector<Case> parse(const std::vector<uint8_t>& data) {
    static const char magic[9] = "SFUVEC01";
    require(data.size() >= 16, "file shorter than its header");
    require(std::memcmp(data.data(), magic, 8) == 0, "bad magic (want SFUVEC01)");
    Reader r(data);
    r.pos = 8;
    require(r.u32() == 2, "unsupported format version");
    const uint32_t n_cases = r.u32();
    require(n_cases > 0, "file declares zero cases");
    require(n_cases <= 1000000, "implausible case count");
    std::vector<Case> cases;
    cases.reserve(n_cases);
    for (uint32_t ci = 0; ci < n_cases; ++ci) {
        const uint32_t rec_bytes = r.u32();
        r.need(rec_bytes);
        const size_t rec_end = r.pos + rec_bytes;
        Case c;
        c.opcode = r.u32();
        c.M = r.u32();
        c.N = r.u32();
        c.seed = r.u32();
        c.timeout = r.u32();
        c.op = r.str();
        c.cls = r.str();
        c.label = r.str();
        bool known = (c.opcode == 0);      // 0 = multi-op case
        for (uint32_t op : REQUIRED_OPS) known = known || (c.opcode == op);
        require(known, "case opcode is not a legal gen-2 SFU opcode");
        require(c.M >= 1 && c.M <= 4095 && c.N >= 16 && c.N <= 1024 && c.N % 16 == 0,
                "case shape out of range");
        require(c.timeout >= 1 && c.timeout <= 100000000, "case timeout out of range");
        require(!c.op.empty() && !c.cls.empty() && !c.label.empty(), "empty case name");
        const uint32_t n_prog = r.u32();
        require(n_prog >= 1 && n_prog <= 4096, "program length out of range");
        for (uint32_t i = 0; i < n_prog; ++i) c.prog.push_back(r.u64());
        const uint32_t n_pre = r.u32();
        require(n_pre <= 4096, "pre-load count out of range");
        for (uint32_t i = 0; i < n_pre; ++i) {
            Preload p;
            p.buf = r.u32();
            p.off = r.u32();
            const uint32_t mode = r.u32();
            const uint32_t nbytes = r.u32();
            check_region(p.buf, p.off, nbytes);
            if (mode == 0) {
                p.data = r.bytes(nbytes);
            } else {
                require(mode == 1, "unknown pre-load mode");
                require(nbytes % 2 == 0, "odd fill length");
                const uint32_t pat = r.u32();
                p.data.resize(nbytes);
                for (uint32_t b = 0; b < nbytes; b += 2) {
                    p.data[b] = uint8_t(pat & 0xFF);
                    p.data[b + 1] = uint8_t((pat >> 8) & 0xFF);
                }
            }
            c.pre.push_back(std::move(p));
        }
        const uint32_t n_chk = r.u32();
        require(n_chk >= 1 && n_chk <= 4096, "check count out of range");
        bool has_value_check = false;
        for (uint32_t i = 0; i < n_chk; ++i) {
            Check k;
            k.kind = r.u32();
            k.buf = r.u32();
            k.off = r.u32();
            const uint32_t nbytes = r.u32();
            k.cols = r.u32();
            k.band = r.u32();
            k.ceiling = r.u32();
            require(k.kind >= CHK_FP16 && k.kind <= CHK_SMAX, "unknown check kind");
            if (k.kind == CHK_SREG) {
                require(k.buf < 16 && nbytes == 2, "bad scale-register check");
            } else {
                check_region(k.buf, k.off, nbytes);
            }
            if (k.kind == CHK_FP16) {
                require(nbytes % 2 == 0 && k.cols >= 1, "bad FP16 check geometry");
                require(k.band <= 0x7FFF && k.ceiling <= 0x7FFF, "bad FP16 band");
            } else if (k.kind == CHK_SMAX) {
                // The last header field is an `exact` flag here, not a ULP
                // count: this file format cannot give softmax a tolerance.
                require(nbytes % 2 == 0 && k.cols >= 1, "bad FP16 check geometry");
                require(k.band == 0 && k.ceiling <= 1, "bad masked-softmax check");
                k.exact = (k.ceiling == 1);
                k.ceiling = 0;
            } else {
                require(k.band == 0 && k.ceiling == 0, "band on a non-FP16 check");
            }
            if (k.kind == CHK_I8) require(k.cols >= 1, "bad INT8 check geometry");
            if (k.kind != CHK_RAW) has_value_check = true;
            k.exp = r.bytes(nbytes);
            if (k.kind == CHK_SMAX) k.mask = r.bytes(nbytes);
            c.chk.push_back(std::move(k));
        }
        require(has_value_check, "case has no value check");
        require(r.pos == rec_end, "case record length does not match its contents");
        cases.push_back(std::move(c));
    }
    require(r.pos == data.size(), "trailing bytes after the last case");
    return cases;
}

static int fp16_ord(uint16_t h) {
    int mag = int(h & 0x7FFF);
    return (h & 0x8000) ? -mag : mag;
}

// Per (op, class) FP16 error distribution of the transcendental ops.
struct Dist {
    uint64_t elems = 0, mismatched = 0, over_band = 0, over_ceiling = 0;
    uint64_t signed_zero = 0, nonfinite = 0;
    uint32_t band = 0, ceiling = 0, cases = 0;
    bool report_only = false;          // holds --softmax-mode report elements
    std::map<int, uint64_t> hist;      // ULP distance -> element count
    int max_ulp = 0;
    std::string max_where;
};

struct OpTotals {
    uint64_t cases = 0, failed = 0, fp16 = 0, i8 = 0, guard = 0, sreg = 0, mismatches = 0;
};

struct ClassTotals {
    uint64_t cases = 0, failed = 0, mismatches = 0;
    int lines = 0;                     // mismatch lines printed for this class
};

// Masked-softmax tiles (CHK_SMAX) over the whole run.  "numeric" elements
// are the visible-key elements of tiles that are not exact by construction;
// only those follow --softmax-mode.
struct SoftmaxTotals {
    uint64_t tiles = 0, exact_tiles = 0, numeric = 0, exact = 0, masked = 0;
    uint64_t no_ulp = 0, failing = 0;  // no_ulp: non-finite / signed-zero differences
    std::map<int, uint64_t> hist;      // numeric elements: ULP distance -> count
};

struct Run {
    // --softmax-mode: report (never fail on a numeric distance) or ceiling=N.
    bool sm_report = true;
    uint32_t sm_ceiling = 0;
    SoftmaxTotals sm;
    std::map<std::string, OpTotals> per_op;
    std::map<std::pair<std::string, std::string>, ClassTotals> per_class;
    std::map<std::string, std::map<std::pair<uint32_t, uint32_t>, uint32_t>> shapes;
    std::map<std::pair<std::string, std::string>, Dist> dist;
    std::map<uint32_t, uint32_t> by_opcode;
    uint64_t value_checks = 0;
    // Mismatch lines are capped per check and per (op, class) so that one
    // noisy class cannot hide another; every mismatch is still counted.
    // `--max-lines N` raises both caps (evidence logs).
    int max_lines_per_check = 4;
    int max_lines_per_class = 16;
    uint64_t suppressed = 0;
};

static void print_ulp_counts(const std::map<int, uint64_t>& hist) {
    // Exact counts up to 8 ULP, power-of-two buckets above.
    std::map<int, uint64_t> wide;
    for (const auto& kv : hist) {
        if (kv.first <= 8) {
            std::printf(" %d:%llu", kv.first, static_cast<unsigned long long>(kv.second));
        } else {
            int lo = 8;
            while (lo * 2 < kv.first) lo *= 2;
            wide[lo] += kv.second;
        }
    }
    for (const auto& kv : wide)
        std::printf(" %d-%d:%llu", kv.first + 1, kv.first * 2,
                    static_cast<unsigned long long>(kv.second));
}

static bool may_print(Run& run, const Case& c, int printed_for_check) {
    ClassTotals& ct = run.per_class[{c.op, c.cls}];
    if (printed_for_check >= run.max_lines_per_check || ct.lines >= run.max_lines_per_class) {
        ++run.suppressed;
        return false;
    }
    ++ct.lines;
    return true;
}

// Returns the number of failing elements / bytes of one check.
static uint64_t run_check(Run& run, const Case& c, const Check& k, SimHarness& s) {
    OpTotals& tot = run.per_op[c.op];
    uint64_t bad = 0;
    int printed = 0;
    if (k.kind == CHK_SREG) {
        const uint16_t exp = uint16_t(k.exp[0]) | (uint16_t(k.exp[1]) << 8);
        const uint16_t got = uint16_t(
            s.dut->rootp->taccel_top__DOT__u_regfile__DOT__scale_regs[k.buf]);
        ++tot.sreg;
        if (got != exp) {
            ++bad;
            if (may_print(run, c, printed))
                std::printf("MISMATCH %s: scale_reg[%u] expected=0x%04x actual=0x%04x\n",
                            c.label.c_str(), k.buf, exp, got);
        }
        return bad;
    }
    const auto got = sram_read_bytes(s.dut.get(), int(k.buf), k.off, k.exp.size());
    if (k.kind == CHK_RAW || k.kind == CHK_I8) {
        (k.kind == CHK_RAW ? tot.guard : tot.i8) += k.exp.size();
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] == k.exp[i]) continue;
            ++bad;
            if (!may_print(run, c, printed)) continue;
            ++printed;
            if (k.kind == CHK_I8)
                std::printf("MISMATCH %s: int8 %s+0x%x elem %zu (row %zu col %zu) "
                            "expected=%d (0x%02x) actual=%d (0x%02x)\n",
                            c.label.c_str(), BUF_NAME[k.buf], k.off, i, i / k.cols,
                            i % k.cols, int(int8_t(k.exp[i])), k.exp[i],
                            int(int8_t(got[i])), got[i]);
            else
                std::printf("MISMATCH %s: guard byte %s+0x%zx (outside the destination) "
                            "expected=0x%02x actual=0x%02x\n",
                            c.label.c_str(), BUF_NAME[k.buf], size_t(k.off) + i,
                            k.exp[i], got[i]);
        }
        return bad;
    }
    // FP16 tile.  In a masked-softmax tile an element is "numeric" (follows
    // --softmax-mode) unless the tile is exact by construction or the golden
    // mask image says the position is masked; everything else in this loop
    // is the same for both kinds.
    const bool smax = (k.kind == CHK_SMAX);
    const bool characterize = (c.op == "gelu" || c.op == "masked_softmax");
    Dist* dist = nullptr;
    if (characterize) {
        dist = &run.dist[{c.op, c.cls}];
        dist->band = k.band;
        if (smax && !k.exact && run.sm_report)
            dist->report_only = true;
        else
            dist->ceiling = std::max(dist->ceiling,
                                     (smax && !k.exact) ? run.sm_ceiling : k.ceiling);
        ++dist->cases;
    }
    const size_t n = k.exp.size() / 2;
    tot.fp16 += n;
    uint64_t t_numeric = 0, t_masked = 0, t_no_ulp = 0;   // this tile (CHK_SMAX)
    std::map<int, uint64_t> t_hist;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t e = uint16_t(k.exp[2 * i]) | (uint16_t(k.exp[2 * i + 1]) << 8);
        const uint16_t g = uint16_t(got[2 * i]) | (uint16_t(got[2 * i + 1]) << 8);
        const bool masked = smax && (k.mask[2 * i] | k.mask[2 * i + 1]) == 0;
        const bool numeric = smax && !k.exact && !masked;
        // What this element is held to.
        const bool report_only = numeric && run.sm_report;
        const uint32_t ceiling = numeric ? run.sm_ceiling : k.ceiling;
        if (masked) ++t_masked;
        if (numeric) ++t_numeric;
        if (dist) ++dist->elems;
        if (e == g) {
            if (dist) ++dist->hist[0];
            if (numeric) ++t_hist[0];
            continue;
        }
        const bool special = ((e & 0x7C00) == 0x7C00) || ((g & 0x7C00) == 0x7C00);
        const bool zero_sign = ((e | g) & 0x7FFF) == 0;
        int ulp = fp16_ord(g) - fp16_ord(e);
        if (ulp < 0) ulp = -ulp;
        bool fail;
        const char* why;
        if (special) {
            fail = true;
            why = masked ? "masked position is not +0" : "non-finite encoding differs";
        } else if (zero_sign) {
            fail = true;
            why = masked ? "masked position is not +0" : "signed zero differs";
        } else {
            fail = !report_only && uint32_t(ulp) > ceiling;
            why = masked ? "masked position is not +0"
                  : ceiling == 0 ? "not bit-exact" : "over the asserted ceiling";
        }
        if (numeric) {
            if (special || zero_sign) ++t_no_ulp;
            else ++t_hist[ulp];
        }
        if (dist) {
            ++dist->mismatched;
            if (special) {
                ++dist->nonfinite;
            } else if (zero_sign) {
                ++dist->signed_zero;
            } else {
                ++dist->hist[ulp];
                if (uint32_t(ulp) > k.band) ++dist->over_band;
                if (!report_only && uint32_t(ulp) > ceiling) ++dist->over_ceiling;
                if (ulp > dist->max_ulp) {
                    char where[256];
                    std::snprintf(where, sizeof where,
                                  "%s row %zu col %zu expected=0x%04x actual=0x%04x",
                                  c.label.c_str(), i / k.cols, i % k.cols, e, g);
                    dist->max_ulp = ulp;
                    dist->max_where = where;
                }
            }
        }
        if (!fail) continue;
        ++bad;
        if (!may_print(run, c, printed)) continue;
        ++printed;
        std::printf("MISMATCH %s: fp16 %s+0x%x elem %zu (row %zu col %zu) "
                    "expected=0x%04x actual=0x%04x |ulp|=%d (%s; policy band %u, "
                    "asserted <= %u)\n",
                    c.label.c_str(), BUF_NAME[k.buf], k.off, i, i / k.cols, i % k.cols,
                    e, g, special ? -1 : ulp, why, k.band, ceiling);
    }
    if (smax) {
        // One line per masked-softmax tile, in both modes.
        SoftmaxTotals& sm = run.sm;
        ++sm.tiles;
        if (k.exact) ++sm.exact_tiles;
        sm.numeric += t_numeric;
        sm.exact += n - t_numeric;
        sm.masked += t_masked;
        sm.no_ulp += t_no_ulp;
        sm.failing += bad;
        for (const auto& kv : t_hist) sm.hist[kv.first] += kv.second;
        std::printf("SOFTMAX %s: %s+0x%x numeric_elems=%llu ulp:count", c.label.c_str(),
                    BUF_NAME[k.buf], k.off, static_cast<unsigned long long>(t_numeric));
        print_ulp_counts(t_hist);
        std::printf(" no_ulp=%llu | bit_exact_elems=%llu (masked=%llu%s) | failing=%llu\n",
                    static_cast<unsigned long long>(t_no_ulp),
                    static_cast<unsigned long long>(n - t_numeric),
                    static_cast<unsigned long long>(t_masked),
                    k.exact ? ", tile exact by construction" : "",
                    static_cast<unsigned long long>(bad));
    }
    return bad;
}

static bool run_case(Run& run, const Case& c) {
    OpTotals& tot = run.per_op[c.op];
    ClassTotals& ctot = run.per_class[{c.op, c.cls}];
    ++tot.cases;
    ++ctot.cases;
    ++run.shapes[c.op][{c.M, c.N}];
    ++run.by_opcode[c.opcode];
    // A multi-op case also counts for every gen-2 opcode its program runs.
    if (c.opcode == 0)
        for (uint64_t w : c.prog) {
            const uint32_t op = uint32_t(w >> 59);
            if (op >= 0x17 && op <= 0x1F) ++run.by_opcode[0x100 | op];
        }

    SimHarness s(1 << 20);
    for (const auto& p : c.pre)
        sram_write_bytes(s.dut.get(), int(p.buf), p.off, p.data);
    s.load(c.prog);
    uint64_t bad = 0;
    bool ran = true;
    try {
        s.run(int(c.timeout));
    } catch (const std::runtime_error&) {
        ran = false;
        ++bad;
        std::printf("MISMATCH %s: timeout, no HALT within %u cycles\n",
                    c.label.c_str(), c.timeout);
    }
    if (ran && s.dut->fault) {
        ++bad;
        std::printf("MISMATCH %s: unexpected fault, fault_code=%d\n",
                    c.label.c_str(), int(s.dut->fault_code));
    } else if (ran && !s.dut->done) {
        ++bad;
        std::printf("MISMATCH %s: stopped without done\n", c.label.c_str());
    }
    if (s.dut->rootp->taccel_top__DOT__obs_forbidden_overlap_violation_q) {
        ++bad;
        std::printf("MISMATCH %s: obs_forbidden_overlap_violation_q set\n",
                    c.label.c_str());
    }
    // The memory image is compared even after a fault / timeout so that the
    // report shows what the DUT did write.
    for (const auto& k : c.chk) {
        if (k.kind != CHK_RAW) ++run.value_checks;
        bad += run_check(run, c, k, s);
    }
    tot.mismatches += bad;
    ctot.mismatches += bad;
    if (bad) {
        ++tot.failed;
        ++ctot.failed;
        std::printf("FAIL: %s (op=%s class=%s M=%u N=%u seed=%u): %llu failing "
                    "element(s)\n", c.label.c_str(), c.op.c_str(), c.cls.c_str(),
                    c.M, c.N, c.seed, static_cast<unsigned long long>(bad));
    }
    return bad == 0;
}

static void print_hist(const Dist& d) {
    std::printf("      ulp:count ");
    print_ulp_counts(d.hist);
    std::printf("\n");
}

// --softmax-mode value: "report" or "ceiling=N" (N = FP16 ULPs, 0..65535).
static bool parse_softmax_mode(const std::string& text, bool& report, uint32_t& ceiling) {
    if (text == "report") {
        report = true;
        ceiling = 0;
        return true;
    }
    const std::string key = "ceiling=";
    if (text.compare(0, key.size(), key) != 0) return false;
    const std::string digits = text.substr(key.size());
    if (digits.empty() || digits.size() > 5) return false;
    uint32_t value = 0;
    for (char ch : digits) {
        if (ch < '0' || ch > '9') return false;
        value = value * 10 + uint32_t(ch - '0');
    }
    if (value > 65535) return false;
    report = false;
    ceiling = value;
    return true;
}

static int main_vectors(const char* binary, const std::string& path, int max_lines,
                        const std::string& softmax_mode) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        std::printf("FAIL: sfu vectors: could not open %s\n", path.c_str());
        return 1;
    }
    const std::vector<uint8_t> data((std::istreambuf_iterator<char>(stream)),
                                    std::istreambuf_iterator<char>());
    std::vector<Case> cases;
    try {
        cases = parse(data);
    } catch (const std::runtime_error& e) {
        std::printf("FAIL: sfu vectors: malformed file %s: %s\n", path.c_str(), e.what());
        return 1;
    }

    Run run;
    if (!parse_softmax_mode(softmax_mode, run.sm_report, run.sm_ceiling)) {
        std::printf("FAIL: sfu vectors: --softmax-mode wants report or ceiling=N "
                    "(N = 0..65535 FP16 ULP), got '%s'\n", softmax_mode.c_str());
        return 1;
    }
    if (max_lines > 0) run.max_lines_per_check = run.max_lines_per_class = max_lines;
    uint64_t passed = 0;
    for (const auto& c : cases) passed += run_case(run, c) ? 1 : 0;
    if (run.suppressed)
        std::printf("(%llu further mismatch line(s) not printed, all are counted; "
                    "rerun with --max-lines N for the full list)\n",
                    static_cast<unsigned long long>(run.suppressed));

    std::printf("\n== SFU vectors: case counts per op and shape (MxN:cases) ==\n");
    for (const auto& op : run.shapes) {
        std::printf("  %-15s", op.first.c_str());
        for (const auto& sh : op.second)
            std::printf(" %ux%u:%u", sh.first.first, sh.first.second, sh.second);
        std::printf("\n");
    }

    std::printf("\n== SFU vectors: per-op totals ==\n");
    std::printf("  %-15s %6s %6s %10s %10s %10s %7s %10s\n", "op", "cases", "failed",
                "fp16_elems", "int8_elems", "guard_byte", "sregs", "mismatches");
    for (const auto& op : run.per_op) {
        const OpTotals& t = op.second;
        std::printf("  %-15s %6llu %6llu %10llu %10llu %10llu %7llu %10llu\n",
                    op.first.c_str(),
                    static_cast<unsigned long long>(t.cases),
                    static_cast<unsigned long long>(t.failed),
                    static_cast<unsigned long long>(t.fp16),
                    static_cast<unsigned long long>(t.i8),
                    static_cast<unsigned long long>(t.guard),
                    static_cast<unsigned long long>(t.sreg),
                    static_cast<unsigned long long>(t.mismatches));
    }

    std::printf("\n== SFU vectors: characterization of the transcendental ops ==\n"
                "   (every other op is asserted bit-exact; 'policy' is the frozen\n"
                "   per-op band, 'asserted' is what fails this gate)\n");
    for (const auto& kv : run.dist) {
        const Dist& d = kv.second;
        char asserted[96];
        if (d.report_only)
            std::snprintf(asserted, sizeof asserted,
                          "asserted: masked positions only (--softmax-mode report)");
        else
            std::snprintf(asserted, sizeof asserted, "asserted<=%u%s", d.ceiling,
                          d.ceiling > d.band ? " (ceiling above policy)" : "");
        std::printf("  %s/%s: cases=%u elems=%llu policy<=%u %s | "
                    "differing=%llu over_policy=%llu over_asserted=%llu max=%d ULP | "
                    "signed_zero_diff=%llu nonfinite_diff=%llu\n",
                    kv.first.first.c_str(), kv.first.second.c_str(), d.cases,
                    static_cast<unsigned long long>(d.elems), d.band, asserted,
                    static_cast<unsigned long long>(d.mismatched),
                    static_cast<unsigned long long>(d.over_band),
                    static_cast<unsigned long long>(d.over_ceiling), d.max_ulp,
                    static_cast<unsigned long long>(d.signed_zero),
                    static_cast<unsigned long long>(d.nonfinite));
        print_hist(d);
        if (d.max_ulp)
            std::printf("      max at %s\n", d.max_where.c_str());
    }

    // One line, in both modes: the visible-key elements at each ULP distance.
    {
        const SoftmaxTotals& sm = run.sm;
        char mode[64];
        if (run.sm_report)
            std::snprintf(mode, sizeof mode, "report (numeric distances never fail)");
        else
            std::snprintf(mode, sizeof mode, "ceiling=%u (fails above %u ULP)",
                          run.sm_ceiling, run.sm_ceiling);
        std::printf("\nSOFTMAX SUMMARY mode=%s: tiles=%llu numeric_elems=%llu ulp:count",
                    mode, static_cast<unsigned long long>(sm.tiles),
                    static_cast<unsigned long long>(sm.numeric));
        print_ulp_counts(sm.hist);
        std::printf(" no_ulp=%llu | bit_exact_elems=%llu (masked=%llu, %llu tile(s) exact "
                    "by construction) | failing=%llu\n",
                    static_cast<unsigned long long>(sm.no_ulp),
                    static_cast<unsigned long long>(sm.exact),
                    static_cast<unsigned long long>(sm.masked),
                    static_cast<unsigned long long>(sm.exact_tiles),
                    static_cast<unsigned long long>(sm.failing));
    }

    std::printf("\n== SFU vectors: failing classes ==\n");
    bool any_failed = false;
    for (const auto& kv : run.per_class) {
        const ClassTotals& t = kv.second;
        if (!t.failed) continue;
        any_failed = true;
        std::printf("  %s/%s: %llu of %llu case(s) failed, %llu failing element(s)\n",
                    kv.first.first.c_str(), kv.first.second.c_str(),
                    static_cast<unsigned long long>(t.failed),
                    static_cast<unsigned long long>(t.cases),
                    static_cast<unsigned long long>(t.mismatches));
    }
    if (!any_failed) std::printf("  none\n");

    bool ok = (passed == cases.size()) && !cases.empty() && run.value_checks > 0;
    for (uint32_t op : REQUIRED_OPS) {
        if (run.by_opcode[op] == 0) {
            std::printf("FAIL: sfu vectors: no case for opcode 0x%02x\n", op);
            ok = false;
        }
    }
    std::printf("\n%llu / %zu SFU vector cases passed (%llu value checks, file %s, "
                "binary %s)\n",
                static_cast<unsigned long long>(passed), cases.size(),
                static_cast<unsigned long long>(run.value_checks), path.c_str(), binary);
    return ok ? 0 : 1;
}

}  // namespace sfuvec

// MAX_ABS_REDUCE (0x1F) must fold every lane of an 8-element chunk into the
// running maximum (2026-12-28, added with software/tools/mutation_probe.py).
// The std fixture's maximum sits at element 322 (lane 2) and the all_zero one
// has none, so a fold that skipped a lane passed both (mutation
// `sfu_maxabs_lane`, lane 7 of the synthesizable datapath).  One run per lane:
// a 16x64 FP16 tile of 1.0 with a single -4.0 at an element whose index is
// `lane` mod 8, each in a different chunk.  Golden model: max_abs = 4.0, so
// scale_regs[5] = np.float16(127 / 4.0) = 0x4FF0 and scale_regs[6] =
// np.float16(4.0 / 127) = 0x2808 whichever lane holds the maximum.
static void test_g2_max_abs_reduce_every_lane() {
    char nm[48];
    for (int lane = 0; lane < 8; ++lane) {
        std::snprintf(nm, sizeof(nm), "g2_max_abs_reduce_lane_%d", lane);
        std::vector<uint8_t> tile(size_t(G2_M) * G2_N * 2);
        for (size_t i = 0; i < tile.size(); i += 2) { tile[i] = 0x00; tile[i + 1] = 0x3C; }
        const size_t hot = size_t(8 * (3 + 17 * lane) + lane);
        tile[2 * hot + 1] = 0xC4;
        SimHarness s;
        sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, tile);
        s.load({
            insn::CONFIG_TILE(1, 4, 1),
            insn::R_TYPE(0x1F, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, 0,
                         BUF_ABUF_ID, 0, 5, 1),
            insn::SYNC(0b100),
            insn::HALT(),
        });
        s.run(250000);
        if (s.dut->fault || !s.dut->done) TEST_FAIL(nm, "did not halt cleanly");
        uint16_t g5 = scale_reg(s, 5), g6 = scale_reg(s, 6);
        if (g5 != 0x4FF0 || g6 != 0x2808) {
            std::fprintf(stderr, "%s: element %zu = -4.0: reg5 got=%04x exp=4ff0  "
                         "reg6 got=%04x exp=2808\n", nm, hot, g5, g6);
            TEST_FAIL(nm, "the maximum in this lane was not folded into the result");
        }
        TEST_PASS(nm);
    }
}

// CONFIG_TILE m_exact (bits [27:16], isa_spec.md "C-type"): nonzero -> the SFU
// processes exactly m_exact rows; 0 -> the padded (M+1)*16.  No hand-written
// test set it, so an off-by-one in the row count was visible only to the
// generated test_sfu_vectors cases (mutation `sfu_m_exact_plus1`).  VADD_FP32
// on the std fixture with m_exact = 1, 5 and 15 of the 16 rows: the leading
// m_exact rows must equal the golden rows bit for bit and every later
// destination row must keep its 0xA5 fill.
static void test_g2_m_exact_row_count() {
    const std::string d = "fixtures/gen2/vadd_fp32/std";
    static const int rows[] = {1, 5, 15};
    char nm[48];
    for (int m_exact : rows) {
        std::snprintf(nm, sizeof(nm), "g2_m_exact_%d_rows_vadd", m_exact);
        auto s1 = read_binary_file(nm, d + "/input_src1.raw");
        auto s2 = read_binary_file(nm, d + "/input_src2.raw");
        auto expected = read_binary_file(nm, d + "/expected_out.raw");
        const size_t row_bytes = size_t(G2_N) * 2;
        const size_t done_bytes = size_t(m_exact) * row_bytes;
        std::fill(expected.begin() + long(done_bytes), expected.end(), uint8_t(0xA5));
        SimHarness s;
        sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S1) * 16, s1);
        sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_S2) * 16, s2);
        sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(G2_DST) * 16,
                         std::vector<uint8_t>(G2_OUT_BYTES, 0xA5));
        s.load({
            insn::CONFIG_TILE(1, 4, 1) | (uint64_t(m_exact) << 16),
            insn::R_TYPE(0x19, BUF_ABUF_ID, G2_S1, BUF_ABUF_ID, G2_S2,
                         BUF_ABUF_ID, G2_DST, 0, 1),
            insn::SYNC(0b100),
            insn::HALT(),
        });
        s.run(250000);
        if (s.dut->fault || !s.dut->done) TEST_FAIL(nm, "did not halt cleanly");
        auto got = sram_read_bytes(s.dut.get(), BUF_ABUF_ID,
                                   size_t(G2_DST) * 16, G2_OUT_BYTES);
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] == expected[i]) continue;
            std::fprintf(stderr, "%s: dst row %zu byte %zu got=%02x exp=%02x (%s)\n",
                         nm, i / row_bytes, i % row_bytes, got[i], expected[i],
                         i < done_bytes ? "inside the m_exact rows"
                                        : "past the m_exact rows: must be untouched");
            TEST_FAIL(nm, "m_exact row count not honoured");
        }
        TEST_PASS(nm);
    }
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    if (argc == 3 && std::string(argv[1]) == "--ln-vectors") {
        test_layernorm_vectors(argv[2]);
        std::printf("\n%d / %d LN quality vectors passed\n", tests_pass, tests_run);
        return tests_pass == tests_run ? 0 : 1;
    }
    // --vectors FILE [--softmax-mode report|ceiling=N] [--max-lines N]
    if (argc >= 2 && std::string(argv[1]) == "--vectors") {
        int max_lines = 0;
        std::string softmax_mode = "report";
        bool usage = (argc < 3) || (argc % 2 == 0);
        for (int i = 3; !usage && i + 1 < argc; i += 2) {
            const std::string opt = argv[i];
            if (opt == "--max-lines") {
                max_lines = std::atoi(argv[i + 1]);
                if (max_lines <= 0) {
                    std::printf("FAIL: sfu vectors: --max-lines needs a positive count\n");
                    return 1;
                }
            } else if (opt == "--softmax-mode") {
                softmax_mode = argv[i + 1];
            } else {
                usage = true;
            }
        }
        if (usage) {
            std::printf("FAIL: sfu vectors: usage: --vectors FILE "
                        "[--softmax-mode report|ceiling=N] [--max-lines N]\n");
            return 1;
        }
        return sfuvec::main_vectors(argv[0], argv[2], max_lines, softmax_mode);
    }

    test_bug1_scale_visibility_diagnostic();
    test_bug1_full_chain_diagnostic();
    // 2026-05-23 Phase B/C: gen-1 SFU test functions stripped (the 9 tests
    // for OP_SOFTMAX, OP_LAYERNORM, OP_GELU, OP_SOFTMAX_ATTNV,
    // OP_MASKED_SOFTMAX, OP_MASKED_SOFTMAX_ATTNV — now illegal at decode).
    test_g2_vadd_fp32();
    test_g2_layernorm_fp32();
    test_g2_gelu_fp32();
    test_g2_gelu_saturated_tail();
    test_g2_dequant_accum_fp32();
    test_g2_quant_fp32_int8();
    test_g2_masked_softmax_fp32();
    test_g2_max_abs_reduce_fp32();
    test_g2_dequant_accum_fp32_scaled();
    test_g2_scale_chain();
    test_g2_max_abs_reduce_every_lane();
    test_g2_m_exact_row_count();

    std::printf("\n%d / %d tests passed\n", tests_pass, tests_run);
    if (tests_pass != tests_run) std::exit(1);
    return 0;
}
