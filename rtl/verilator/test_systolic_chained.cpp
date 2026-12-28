// Verilator top-level tests for chained systolic mode.

#include "Vtaccel_top.h"
#include "Vtaccel_top___024root.h"
#include "verilated.h"
#include "include/systolic_test_utils.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace systolic_test;

#include "test_runner.h"

namespace {

constexpr int ST_READ_REQ = 2;
constexpr int ST_READ_USE = 3;
constexpr int ST_DRAIN_WR = 5;
constexpr int ST_A_LOAD_REQ = 6;
constexpr int ST_A_LOAD_LATCH = 7;
constexpr int ST_INIT_TILE = 1;
constexpr int CHAIN_TOTAL_STEPS = 16 + (2 * (16 - 1));
// Weight reads issue on the READ_USE read-ahead (rd_lane_w = lane+1 < 16),
// so lanes 0..14 issue rows 1..15 and the chained-flush tail starting at
// lane 15 issues nothing: the zero-read window is lanes 15..45.
constexpr int CHAIN_ZERO_READ_START = 15;

using Row = std::array<int8_t, 16>;

struct ChainedArrayRef {
  std::array<std::array<int8_t, 15>, 16> a_skew{};
  std::array<std::array<int8_t, 15>, 16> b_skew{};
  std::array<std::array<int8_t, 16>, 16> a_out{};
  std::array<std::array<int8_t, 16>, 16> b_out{};
  std::array<std::array<int32_t, 16>, 16> acc{};

  void reset() {
    for (int i = 0; i < 16; ++i) {
      for (int j = 0; j < 16; ++j) {
        a_out[i][j] = 0;
        b_out[i][j] = 0;
        acc[i][j] = 0;
      }
      for (int s = 0; s < 15; ++s) {
        a_skew[i][s] = 0;
        b_skew[i][s] = 0;
      }
    }
  }

  void step(const Row& a_row, const Row& b_row, bool step_en, bool clear_acc) {
    Row a_edge{};
    Row b_edge{};
    auto next_a_out = a_out;
    auto next_b_out = b_out;
    auto next_acc = acc;
    auto next_a_skew = a_skew;
    auto next_b_skew = b_skew;

    for (int i = 0; i < 16; ++i) {
      a_edge[i] = (i == 0) ? a_row[i] : a_skew[i][i - 1];
      b_edge[i] = (i == 0) ? b_row[i] : b_skew[i][i - 1];
    }

    for (int i = 0; i < 16; ++i) {
      for (int j = 0; j < 16; ++j) {
        int8_t pe_a = (j == 0) ? a_edge[i] : a_out[i][j - 1];
        int8_t pe_b = (i == 0) ? b_edge[j] : b_out[i - 1][j];
        next_a_out[i][j] = clear_acc ? 0 : pe_a;
        next_b_out[i][j] = clear_acc ? 0 : pe_b;
        if (clear_acc)
          next_acc[i][j] = 0;
        else if (step_en)
          next_acc[i][j] = acc[i][j] + int32_t(pe_a) * int32_t(pe_b);
      }
    }

    if (clear_acc) {
      for (int i = 0; i < 16; ++i) {
        for (int s = 0; s < 15; ++s) {
          next_a_skew[i][s] = 0;
          next_b_skew[i][s] = 0;
        }
      }
    } else if (step_en) {
      for (int i = 0; i < 16; ++i) {
        next_a_skew[i][0] = a_row[i];
        next_b_skew[i][0] = b_row[i];
        for (int s = 1; s < 15; ++s) {
          next_a_skew[i][s] = a_skew[i][s - 1];
          next_b_skew[i][s] = b_skew[i][s - 1];
        }
      }
    }

    a_out = next_a_out;
    b_out = next_b_out;
    acc = next_acc;
    a_skew = next_a_skew;
    b_skew = next_b_skew;
  }
};

struct ScheduleTrace {
  std::vector<int> a_load_rows;
  std::vector<int> read_use_lanes;
  std::vector<int> b_stream_rows;
  std::vector<int> zero_read_lanes;
  std::vector<int> drain_rows;
  int read_use_count_before_drain = -1;
};

Row sample_vec16(Vtaccel_top* dut, bool sample_a) {
  auto* r = dut->rootp;
  Row out{};
  for (int idx = 0; idx < 16; ++idx)
    out[idx] = static_cast<int8_t>(sample_a
             ? r->taccel_top__DOT__u_systolic__DOT__u_array__DOT__a_vec[idx]
             : r->taccel_top__DOT__u_systolic__DOT__u_array__DOT__b_vec[idx]);
  return out;
}

void expect_clean_halt(const char* name, Vtaccel_top* dut) {
  if (!dut->done || dut->fault)
    TEST_FAIL(name, "did not halt cleanly");
}

bool check_identity_read_use_inputs(Vtaccel_top* dut,
                                    const int8_t (&a)[16][16],
                                    const int8_t (&eye)[16][16],
                                    int lane) {
  auto* r = dut->rootp;
  for (int idx = 0; idx < 16; ++idx) {
    int8_t exp_a = 0;
    int8_t exp_b = 0;
    if ((lane >= 0) && (lane < 16)) {
      exp_a = a[idx][lane];
      exp_b = eye[lane][idx];
    }

    int8_t got_a = static_cast<int8_t>(r->taccel_top__DOT__u_systolic__DOT__u_array__DOT__a_vec[idx]);
    int8_t got_b = static_cast<int8_t>(r->taccel_top__DOT__u_systolic__DOT__u_array__DOT__b_vec[idx]);
    if ((got_a != exp_a) || (got_b != exp_b)) {
      std::fprintf(stderr,
                   "lane=%d vec[%d] got_a=%d exp_a=%d got_b=%d exp_b=%d\n",
                   lane, idx, int(got_a), int(exp_a), int(got_b), int(exp_b));
      return false;
    }
  }
  return true;
}

void assert_identity_schedule(const char* name, const ScheduleTrace& trace) {
  if (trace.read_use_lanes.size() != CHAIN_TOTAL_STEPS)
    TEST_FAIL(name, "unexpected chained READ_USE length");

  for (int lane = 0; lane < CHAIN_TOTAL_STEPS; ++lane) {
    if (trace.read_use_lanes[lane] != lane) {
      std::fprintf(stderr, "lane progression mismatch idx=%d got=%d exp=%d\n",
                   lane, trace.read_use_lanes[lane], lane);
      TEST_FAIL(name, "lane progression mismatch");
    }
  }

  if (trace.a_load_rows.size() != 16 || trace.b_stream_rows.size() != 16)
    TEST_FAIL(name, "unexpected chained source row count");

  for (int row = 0; row < 16; ++row) {
    if (trace.a_load_rows[row] != row || trace.b_stream_rows[row] != row) {
      std::fprintf(stderr, "read row mismatch idx=%d a_load=%d b_stream=%d exp=%d\n",
                   row, trace.a_load_rows[row], trace.b_stream_rows[row], row);
      TEST_FAIL(name, "source row progression mismatch");
    }
  }

  if (trace.zero_read_lanes.size() != (CHAIN_TOTAL_STEPS - CHAIN_ZERO_READ_START))
    TEST_FAIL(name, "unexpected zero-read window length");

  for (size_t i = 0; i < trace.zero_read_lanes.size(); ++i) {
    int exp_lane = CHAIN_ZERO_READ_START + static_cast<int>(i);
    if (trace.zero_read_lanes[i] != exp_lane) {
      std::fprintf(stderr, "zero-read lane mismatch idx=%zu got=%d exp=%d\n",
                   i, trace.zero_read_lanes[i], exp_lane);
      TEST_FAIL(name, "flush zero window mismatch");
    }
  }

  if (trace.read_use_count_before_drain != CHAIN_TOTAL_STEPS)
    TEST_FAIL(name, "drain started before chained flush completed");

  if (trace.drain_rows.size() != 64)
    TEST_FAIL(name, "unexpected drain row count");

  for (int row = 0; row < 64; ++row) {
    if (trace.drain_rows[row] != row) {
      std::fprintf(stderr, "drain row mismatch idx=%d got=%d exp=%d\n",
                   row, trace.drain_rows[row], row);
      TEST_FAIL(name, "writeback row progression mismatch");
    }
  }
}

bool check_internal_acc_flat(Vtaccel_top* dut, const int32_t (&exp)[16][16], const char* tag) {
  auto* r = dut->rootp;
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) {
      int idx = i * 16 + j;
      int32_t got = static_cast<int32_t>(r->taccel_top__DOT__u_systolic__DOT__acc_flat[idx]);
      if (got != exp[i][j]) {
        std::fprintf(stderr, "%s acc_flat mismatch i=%d j=%d got=%d exp=%d\n",
                     tag, i, j, got, exp[i][j]);
        return false;
      }
    }
  }
  return true;
}

bool compare_ref_acc(Vtaccel_top* dut, const ChainedArrayRef& ref, const char* tag,
                     int cycle, int state, int lane) {
  auto* r = dut->rootp;
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) {
      int idx = i * 16 + j;
      int32_t got = static_cast<int32_t>(r->taccel_top__DOT__u_systolic__DOT__acc_flat[idx]);
      if (got != ref.acc[i][j]) {
        std::fprintf(stderr,
                     "%s ref mismatch cycle=%d state=%d lane=%d i=%d j=%d got=%d exp=%d\n",
                     tag, cycle, state, lane, i, j, got, ref.acc[i][j]);
        return false;
      }
    }
  }
  return true;
}

void test_matmul_identity_schedule() {
  const char* name = "matmul_chained_identity_schedule";
  Sim s;
  ChainedArrayRef ref;
  ScheduleTrace trace;

  int8_t a[16][16] = {};
  int8_t eye[16][16] = {};
  int32_t exp[16][16] = {};
  std::vector<uint64_t> prog;

  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) {
      a[i][j] = static_cast<int8_t>((i * 3 + j) & 0x7F);
      eye[i][j] = (i == j) ? 1 : 0;
    }
  }

  prepare_logical_16x16(s.dram, prog, a, eye, 0x100000, 0x110000);
  matmul_ref(a, eye, exp);

  prog.push_back(insn::CONFIG_TILE(1, 1, 1));
  prog.push_back(insn::MATMUL(BUF_ABUF_ID, 0, BUF_WBUF_ID, 0, BUF_ACCUM_ID, 0, 0, 0));
  prog.push_back(insn::SYNC(0b010));
  prog.push_back(insn::HALT());

  s.load_program(prog);
  ref.reset();
  s.dut->start = 1;
  tick(s.dut.get(), s.dram);
  s.dut->start = 0;

  for (int cycle = 0; cycle < 700000; ++cycle) {
    auto* r = s.dut->rootp;
    int state = r->taccel_top__DOT__u_systolic__DOT__state;
    int lane = r->taccel_top__DOT__u_systolic__DOT__lane_q;

    if (state == ST_INIT_TILE) {
      Row zero{};
      ref.step(zero, zero, false, true);
    } else if (state == ST_READ_USE) {
      trace.read_use_lanes.push_back(lane);
      // Weight read-ahead (rd_lane_w = lane+1) issues on the dedicated
      // WBUF W port (163f0cb), one row/cycle while rd_lane_w < 16; the
      // chained-flush tail issues nothing (zero window).
      if (r->taccel_top__DOT__sys_sram_w_en)
        trace.b_stream_rows.push_back(r->taccel_top__DOT__sys_sram_w_row);
      else
        trace.zero_read_lanes.push_back(lane);
      if (!check_identity_read_use_inputs(s.dut.get(), a, eye, lane))
        TEST_FAIL(name, "unexpected READ_USE inputs");
      ref.step(sample_vec16(s.dut.get(), true), sample_vec16(s.dut.get(), false), true, false);
    } else if ((state == ST_A_LOAD_REQ) || (state == ST_A_LOAD_LATCH)) {
      // A-tile load: ST_A_LOAD_REQ one-shot-primes row 0; ST_A_LOAD_LATCH
      // issues the read-ahead rows 1..15 while latching (f4ebd17). Both on
      // port B.
      if (r->taccel_top__DOT__sys_sram_b_en)
        trace.a_load_rows.push_back(r->taccel_top__DOT__sys_sram_b_row);
    } else if (state == ST_READ_REQ) {
      // One-shot prime of weight lane 0 on the W port.
      if (r->taccel_top__DOT__sys_sram_w_en)
        trace.b_stream_rows.push_back(r->taccel_top__DOT__sys_sram_w_row);
    } else if ((state == ST_DRAIN_WR) && r->taccel_top__DOT__sys_sram_a_we) {
      if (trace.read_use_count_before_drain < 0)
        trace.read_use_count_before_drain = static_cast<int>(trace.read_use_lanes.size());
      trace.drain_rows.push_back(r->taccel_top__DOT__sys_sram_a_row);
    }

    tick(s.dut.get(), s.dram);
    if ((state == ST_INIT_TILE) || (state == ST_READ_USE)) {
      if (!compare_ref_acc(s.dut.get(), ref, "chained-identity", cycle, state, lane))
        TEST_FAIL(name, "reference acc mismatch");
    }

    if (s.dut->done || s.dut->fault)
      break;
  }
  expect_clean_halt(name, s.dut.get());
  assert_identity_schedule(name, trace);
  if (!check_internal_acc_flat(s.dut.get(), exp, "chained-identity"))
    TEST_FAIL(name, "internal acc_flat mismatch");
  if (!check_accum_16x16(s.dut.get(), 0, exp, "chained-identity"))
    TEST_FAIL(name, "ACCUM mismatch");
  TEST_PASS(name);
}

void test_matmul_accumulate_flag() {
  const char* name = "matmul_chained_accumulate_flag";
  Sim s;

  int8_t a[16][16] = {};
  int8_t b[16][16] = {};
  int32_t exp[16][16] = {};
  std::vector<uint64_t> prog;

  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) {
      a[i][j] = 1;
      b[i][j] = (i == j) ? 2 : 0;
    }
  }

  prepare_logical_16x16(s.dram, prog, a, b, 0x120000, 0x130000);
  matmul_ref(a, b, exp);

  prog.push_back(insn::CONFIG_TILE(1, 1, 1));
  prog.push_back(insn::MATMUL(BUF_ABUF_ID, 0, BUF_WBUF_ID, 0, BUF_ACCUM_ID, 0, 0, 0));
  prog.push_back(insn::SYNC(0b010));
  prog.push_back(insn::MATMUL(BUF_ABUF_ID, 0, BUF_WBUF_ID, 0, BUF_ACCUM_ID, 0, 0, 1));
  prog.push_back(insn::SYNC(0b010));
  prog.push_back(insn::HALT());

  s.load_program(prog);
  s.run(800000);
  expect_clean_halt(name, s.dut.get());

  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j)
      exp[i][j] *= 2;

  if (!check_accum_16x16(s.dut.get(), 0, exp, "chained-accumulate"))
    TEST_FAIL(name, "accumulate mismatch");
  TEST_PASS(name);
}

void test_matmul_signed_extremes() {
  const char* name = "matmul_chained_signed_extremes";
  Sim s;

  int8_t a[16][16] = {};
  int8_t b[16][16] = {};
  int32_t exp[16][16] = {};
  std::vector<uint64_t> prog;

  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) {
      a[i][j] = ((i + j) & 1) ? int8_t(-128) : int8_t(127);
      b[i][j] = ((i * 3 + j * 5) & 1) ? int8_t(127) : int8_t(-128);
    }
  }

  prepare_logical_16x16(s.dram, prog, a, b, 0x140000, 0x150000);
  matmul_ref(a, b, exp);

  prog.push_back(insn::CONFIG_TILE(1, 1, 1));
  prog.push_back(insn::MATMUL(BUF_ABUF_ID, 0, BUF_WBUF_ID, 0, BUF_ACCUM_ID, 0, 0, 0));
  prog.push_back(insn::SYNC(0b010));
  prog.push_back(insn::HALT());

  s.load_program(prog);
  s.run(700000);
  expect_clean_halt(name, s.dut.get());
  if (!check_accum_16x16(s.dut.get(), 0, exp, "chained-signed"))
    TEST_FAIL(name, "ACCUM mismatch");
  TEST_PASS(name);
}

void test_matmul_random_regression() {
  const char* name = "matmul_chained_random_regression";
  std::mt19937 rng(24680);
  std::uniform_int_distribution<int> dist(-128, 127);

  for (int tc = 0; tc < 4; ++tc) {
    Sim s;
    int8_t a[16][16] = {};
    int8_t b[16][16] = {};
    int32_t exp[16][16] = {};
    std::vector<uint64_t> prog;

    for (int i = 0; i < 16; ++i) {
      for (int j = 0; j < 16; ++j) {
        a[i][j] = static_cast<int8_t>(dist(rng));
        b[i][j] = static_cast<int8_t>(dist(rng));
      }
    }

    prepare_logical_16x16(s.dram, prog, a, b, 0x160000 + tc * 0x4000, 0x162000 + tc * 0x4000);
    matmul_ref(a, b, exp);

    prog.push_back(insn::CONFIG_TILE(1, 1, 1));
    prog.push_back(insn::MATMUL(BUF_ABUF_ID, 0, BUF_WBUF_ID, 0, BUF_ACCUM_ID, 0, 0, 0));
    prog.push_back(insn::SYNC(0b010));
    prog.push_back(insn::HALT());

    s.load_program(prog);
    s.run(700000);
    expect_clean_halt(name, s.dut.get());
    if (!check_accum_16x16(s.dut.get(), 0, exp, "chained-random"))
      TEST_FAIL(name, "ACCUM mismatch");
  }

  TEST_PASS(name);
}

void test_matmul_k4_boundary_stress() {
  const char* name = "matmul_chained_k4_boundary_stress";
  Sim s;

  int8_t a[16][64] = {};
  int8_t b[64][16] = {};
  int32_t exp[16][16] = {};
  std::vector<uint64_t> prog;

  for (int i = 0; i < 16; ++i) {
    for (int k = 0; k < 64; ++k)
      a[i][k] = ((i + k) & 1) ? int8_t(127) : int8_t(-128);
  }
  for (int k = 0; k < 64; ++k) {
    for (int j = 0; j < 16; ++j)
      b[k][j] = ((k * 7 + j) & 1) ? int8_t(-128) : int8_t(127);
  }

  prepare_logical_16x64x16(s.dram, prog, a, b, 0x180000, 0x190000);
  matmul_ref_16x64x16(a, b, exp);

  prog.push_back(insn::CONFIG_TILE(1, 1, 4));
  prog.push_back(insn::MATMUL(BUF_ABUF_ID, 0, BUF_WBUF_ID, 0, BUF_ACCUM_ID, 0, 0, 0));
  prog.push_back(insn::SYNC(0b010));
  prog.push_back(insn::HALT());

  s.load_program(prog);
  s.run(1100000);
  expect_clean_halt(name, s.dut.get());
  if (!check_accum_16x16(s.dut.get(), 0, exp, "chained-k4"))
    TEST_FAIL(name, "ACCUM mismatch");
  TEST_PASS(name);
}

void test_matmul_multitile_2x2x2() {
  const char* name = "matmul_chained_multitile_2x2x2";
  Sim s;

  int8_t a[32][32] = {};
  int8_t b[32][32] = {};
  int32_t exp[32][32] = {};
  std::vector<uint64_t> prog;

  for (int i = 0; i < 32; ++i) {
    for (int j = 0; j < 32; ++j) {
      a[i][j] = static_cast<int8_t>(((i * 7 + j * 5 + 3) % 11) - 5);
      b[i][j] = static_cast<int8_t>(((i * 3 + j * 9 + 1) % 13) - 6);
    }
  }

  prepare_logical_32x32(s.dram, prog, a, b, 0x1A0000, 0x1C0000);
  matmul_ref_32(a, b, exp);

  prog.push_back(insn::CONFIG_TILE(2, 2, 2));
  prog.push_back(insn::MATMUL(BUF_ABUF_ID, 0, BUF_WBUF_ID, 0, BUF_ACCUM_ID, 0, 0, 0));
  prog.push_back(insn::SYNC(0b010));
  prog.push_back(insn::HALT());

  s.load_program(prog);
  s.run(1200000);
  expect_clean_halt(name, s.dut.get());
  if (!check_accum_32x32(s.dut.get(), 0, exp, "chained-multitile"))
    TEST_FAIL(name, "ACCUM mismatch");
  TEST_PASS(name);
}

// P6k BUG2 reproducer. Faithfully mirrors the codegen tiled-matmul path
// (emit_matmul_w8a16_large_weight_tiled): the SAME 32x32 data as the known-
// exact test_matmul_multitile_2x2x2 (V1), but K is split into two MatmulInsn
// (strip0 flags=0, strip1 flags=1) over a 2x2 OUTPUT-tile grid — exactly
// out_proj/fc1/fc2's structure. Oracle = matmul_ref_32 (exact). Also builds
// the PREDICTED-BUGGY ACCUM from the systolic_controller clear_acc model
// (clear_acc suppressed for the whole flags=1 walk; single pe_acc carried
// across all (m,n) tiles; drain overwrites) so we verify the SPECIFIC
// failure shape, not merely "diverges". DIAGNOSTIC: never aborts the suite.
void test_ksplit_accumulate_diagnostic() {
  // #116: was a DIAGNOSTIC (print-only) while the latent flags=1-multitile
  // K-split accumulate bug was unfixed. Now a HARD regression assertion:
  // the controller per-tile clear_acc + ST_DRAIN_WR read-modify-write fix
  // must make this byte-exact to the correct K-split result.
  const char* name = "matmul_chained_ksplit_accumulate";
  Sim s;
  int8_t a[32][32] = {};
  int8_t b[32][32] = {};
  int32_t exp[32][32] = {};
  std::vector<uint64_t> prog;

  // Identical generator to test_matmul_multitile_2x2x2 (the V1 contrast).
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j) {
      a[i][j] = static_cast<int8_t>(((i * 7 + j * 5 + 3) % 11) - 5);
      b[i][j] = static_cast<int8_t>(((i * 3 + j * 9 + 1) % 13) - 6);
    }
  matmul_ref_32(a, b, exp);  // correct answer (exact int32)

  // Strip partials: exp == P0 (k 0..15) + P1 (k 16..31).
  int32_t P0[32][32] = {}, P1[32][32] = {};
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j) {
      int32_t s0 = 0, s1 = 0;
      for (int k = 0; k < 16; ++k)  s0 += int32_t(a[i][k]) * int32_t(b[k][j]);
      for (int k = 16; k < 32; ++k) s1 += int32_t(a[i][k]) * int32_t(b[k][j]);
      P0[i][j] = s0; P1[i][j] = s1;
    }

  // Predicted-buggy ACCUM: pe_acc carried across all tiles, never cleared in
  // the flags=1 walk; tile order (m0,n0)(m0,n1)(m1,n0)(m1,n1); MATMUL#1
  // (flags=0, per-tile clear — correct) leaves pe = P0 block (m1,n1).
  int32_t pe[16][16];
  for (int r = 0; r < 16; ++r)
    for (int c = 0; c < 16; ++c) pe[r][c] = P0[16 + r][16 + c];
  int32_t predicted[32][32] = {};
  const int order[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  for (int t = 0; t < 4; ++t) {
    int mt = order[t][0], nt = order[t][1];
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c) pe[r][c] += P1[mt * 16 + r][nt * 16 + c];
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c)
        predicted[mt * 16 + r][nt * 16 + c] = pe[r][c];  // drain overwrites
  }

  // K-strips: A_k0=a[:,0:16] [32x16], A_k1=a[:,16:32]; B_k0=b[0:16,:] [16x32],
  // B_k1=b[16:32,:]. Each strip 512 B = 32 units.
  std::vector<uint8_t> ak0(32 * 16), ak1(32 * 16), bk0(16 * 32), bk1(16 * 32);
  for (int r = 0; r < 32; ++r)
    for (int c = 0; c < 16; ++c) {
      ak0[r * 16 + c] = uint8_t(a[r][c]);
      ak1[r * 16 + c] = uint8_t(a[r][16 + c]);
    }
  for (int r = 0; r < 16; ++r)
    for (int c = 0; c < 32; ++c) {
      bk0[r * 32 + c] = uint8_t(b[r][c]);
      bk1[r * 32 + c] = uint8_t(b[16 + r][c]);
    }
  const uint64_t AK0 = 0x200000, AK1 = 0x208000, BK0 = 0x210000, BK1 = 0x218000;
  write_dram_bytes(s.dram, AK0, ak0);
  write_dram_bytes(s.dram, AK1, ak1);
  write_dram_bytes(s.dram, BK0, bk0);
  write_dram_bytes(s.dram, BK1, bk1);
  append_load_sync(prog, 0, AK0, BUF_ABUF_ID, 0,  (32 * 16) / 16);
  append_load_sync(prog, 0, AK1, BUF_ABUF_ID, 32, (32 * 16) / 16);
  append_load_sync(prog, 1, BK0, BUF_WBUF_ID, 0,  (16 * 32) / 16);
  append_load_sync(prog, 1, BK1, BUF_WBUF_ID, 32, (16 * 32) / 16);

  prog.push_back(insn::CONFIG_TILE(2, 2, 1));
  prog.push_back(insn::MATMUL(BUF_ABUF_ID, 0, BUF_WBUF_ID, 0, BUF_ACCUM_ID, 0, 0, 0));
  prog.push_back(insn::SYNC(0b010));
  prog.push_back(insn::CONFIG_TILE(2, 2, 1));
  prog.push_back(insn::MATMUL(BUF_ABUF_ID, 32, BUF_WBUF_ID, 32, BUF_ACCUM_ID, 0, 0, 1));
  prog.push_back(insn::SYNC(0b010));
  prog.push_back(insn::HALT());

  s.load_program(prog);
  s.run(1500000);
  expect_clean_halt(name, s.dut.get());

  int32_t got[32][32];
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j)
      got[i][j] = read_accum_32x32(s.dut.get(), 0, i, j);

  int n_vs_exp = 0, n_vs_pred = 0;
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j) {
      if (got[i][j] != exp[i][j]) n_vs_exp++;
      if (got[i][j] != predicted[i][j]) n_vs_pred++;
    }
  std::printf("ksplit: mismatch vs CORRECT exp           = %d / 1024\n", n_vs_exp);
  std::printf("ksplit: mismatch vs PREDICTED-BUGGY model = %d / 1024\n", n_vs_pred);
  std::printf("ksplit [0][0]   exp=%d pred=%d got=%d\n", exp[0][0], predicted[0][0], got[0][0]);
  std::printf("ksplit [0][16]  exp=%d pred=%d got=%d\n", exp[0][16], predicted[0][16], got[0][16]);
  std::printf("ksplit [15][15] exp=%d pred=%d got=%d\n", exp[15][15], predicted[15][15], got[15][15]);
  std::printf("ksplit [31][31] exp=%d pred=%d got=%d\n", exp[31][31], predicted[31][31], got[31][31]);
  // #116 HARD GATE: K-split flags=1 multitile must be byte-exact to correct.
  // Pre-fix this byte-matched the cross-tile-leak model (n_vs_exp=1014,
  // n_vs_pred=0). Post-fix it must be n_vs_exp==0. If it regresses to the
  // predicted-buggy model, surface that explicitly as the failure context.
  if (n_vs_exp != 0) {
    if (n_vs_pred == 0)
      std::fprintf(stderr, "ksplit REGRESSION: RTL still matches the "
                   "clear_acc-suppressed cross-tile-leak model (#116 unfixed)\n");
    else
      std::fprintf(stderr, "ksplit: diverges from correct (vs_exp=%d) and is "
                   "NOT the known predicted model (vs_pred=%d)\n",
                   n_vs_exp, n_vs_pred);
    TEST_FAIL(name, "K-split flags=1 multitile accumulate not byte-exact");
  }
  TEST_PASS(name);
}

// ---------------------------------------------------------------------------
// --vectors FILE: generated MATMUL shape/data sweep (gen_matmul_vectors.py).
//
// Each case is one program on a freshly reset DUT. Before it starts, all three
// SRAMs are filled with non-zero junk and mirrored in a shadow image; LOAD
// steps and each MATMUL's expected dst span then update the shadow. Every time
// the systolic controller returns to idle the WHOLE of ACCUM, ABUF and WBUF is
// compared with the shadow, so a result element that is wrong, a write outside
// the dst span and a clobbered operand all fail. The expected values come from
// the generator's NumPy oracle; nothing here recomputes a matmul.
// ---------------------------------------------------------------------------
namespace mmvec {

constexpr uint32_t kVersion = 1;
constexpr uint32_t kCaseTag = 0x45534143u;  // "CASE", little-endian
constexpr uint32_t kStepLoad = 1;
constexpr uint32_t kStepMatmul = 2;
constexpr uint32_t kRows[3] = {8192, 16384, 4096};  // ABUF, WBUF, ACCUM
constexpr const char* kBufName[3] = {"ABUF", "WBUF", "ACCUM"};
constexpr uint32_t kMaxSteps = 64;
constexpr uint32_t kMaxName = 96;
constexpr size_t kDramBytes = 16u * 1024u * 1024u;
constexpr size_t kDramDataBase = 0x10000;
constexpr int kStIdle = 0;
// Full-gate floor (skipped with --partial, e.g. for a one-case reproducer):
// the file must still span the legal range, not just be well formed.
constexpr uint32_t kMinGateCases = 200;
constexpr int kMaxReportedCases = 12;
constexpr int kMaxReportedMismatches = 4;
constexpr int kMaxFailedCases = 40;

struct Step {
  uint32_t kind = 0;
  // LOAD
  uint32_t buf = 0, off = 0, rows = 0;
  // MATMUL (m/n/k are one-based tile counts)
  uint32_t m = 0, n = 0, k = 0, m_exact = 0;
  uint32_t src1_buf = 0, src1_off = 0, src2_buf = 0, src2_off = 0;
  uint32_t dst_buf = 0, dst_off = 0, flags = 0;
  size_t payload = 0;  // byte offset of the LOAD data / expected INT32s in the file
};

struct Case {
  std::string name;
  std::vector<Step> steps;
  int matmuls = 0;
};

struct Totals {
  uint64_t cases = 0, failed = 0, matmuls = 0, loads = 0;
  uint64_t result_elements = 0, guard_words = 0, cycles = 0;
  uint64_t accumulate = 0, src2_abuf = 0, multi_matmul_cases = 0, m_exact = 0;
  uint64_t src1_wbuf_src2_abuf = 0, src1_wbuf_src2_wbuf = 0;
  uint32_t min_m = ~0u, max_m = 0, min_n = ~0u, max_n = 0, min_k = ~0u, max_k = 0;
};

[[noreturn]] void bad_file(const std::string& msg) {
  std::fprintf(stderr, "FAIL: matmul_vectors \xe2\x80\x94 %s\n", msg.c_str());
  std::exit(1);
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) bad_file("cannot open " + path);
  std::vector<uint8_t> data;
  uint8_t chunk[65536];
  size_t got;
  while ((got = std::fread(chunk, 1, sizeof(chunk), f)) > 0)
    data.insert(data.end(), chunk, chunk + got);
  const bool err = std::ferror(f) != 0;
  std::fclose(f);
  if (err) bad_file("read error on " + path);
  return data;
}

uint32_t rd32(const std::vector<uint8_t>& d, size_t pos) {
  return uint32_t(d[pos]) | uint32_t(d[pos + 1]) << 8 |
         uint32_t(d[pos + 2]) << 16 | uint32_t(d[pos + 3]) << 24;
}

// Parse and validate the whole file before any simulation: a malformed,
// truncated, padded or empty file is an error, never a short run.
std::vector<Case> parse(const std::vector<uint8_t>& d) {
  size_t pos = 0;
  auto need = [&](size_t n, const char* what) {
    if (n > d.size() - pos) bad_file(std::string("truncated file in ") + what);
  };
  auto u32 = [&](const char* what) {
    need(4, what);
    uint32_t v = rd32(d, pos);
    pos += 4;
    return v;
  };

  if (d.empty()) bad_file("empty file");
  need(8, "magic");
  if (std::memcmp(d.data(), "MMULVEC1", 8) != 0) bad_file("bad magic");
  pos = 8;
  if (u32("version") != kVersion) bad_file("unsupported version");
  const uint32_t n_cases = u32("case count");
  if (n_cases == 0) bad_file("file holds zero cases");
  if (n_cases > 100000) bad_file("implausible case count");

  std::vector<Case> cases;
  cases.reserve(n_cases);
  for (uint32_t ci = 0; ci < n_cases; ++ci) {
    Case c;
    if (u32("case tag") != kCaseTag) bad_file("bad case tag in case " + std::to_string(ci));
    const uint32_t name_len = u32("name length");
    if (name_len == 0 || name_len > kMaxName)
      bad_file("bad name length in case " + std::to_string(ci));
    need(name_len, "case name");
    c.name.assign(reinterpret_cast<const char*>(d.data() + pos), name_len);
    pos += name_len;
    for (char ch : c.name)
      if (ch < 0x21 || ch > 0x7e) bad_file("non-printable case name in case " + std::to_string(ci));
    const uint32_t n_steps = u32("step count");
    if (n_steps == 0 || n_steps > kMaxSteps) bad_file(c.name + ": bad step count");

    size_t dram_bytes = 0;
    for (uint32_t si = 0; si < n_steps; ++si) {
      Step s;
      s.kind = u32("step kind");
      if (s.kind == kStepLoad) {
        s.buf = u32("LOAD");
        s.off = u32("LOAD");
        s.rows = u32("LOAD");
        if (s.buf > 2 || s.rows == 0 || s.rows > kRows[s.buf] || s.off > kRows[s.buf] - s.rows)
          bad_file(c.name + ": LOAD outside its SRAM");
        s.payload = pos;
        need(size_t(s.rows) * 16, "LOAD payload");
        pos += size_t(s.rows) * 16;
        dram_bytes += size_t(s.rows) * 16;
      } else if (s.kind == kStepMatmul) {
        s.m = u32("MATMUL");
        s.n = u32("MATMUL");
        s.k = u32("MATMUL");
        s.m_exact = u32("MATMUL");
        s.src1_buf = u32("MATMUL");
        s.src1_off = u32("MATMUL");
        s.src2_buf = u32("MATMUL");
        s.src2_off = u32("MATMUL");
        s.dst_buf = u32("MATMUL");
        s.dst_off = u32("MATMUL");
        s.flags = u32("MATMUL");
        if (s.m < 1 || s.m > 1024 || s.n < 1 || s.n > 1024 || s.k < 1 || s.k > 1024 ||
            s.m_exact > 0xFFF || s.flags > 1)
          bad_file(c.name + ": MATMUL field out of range");
        // The gated combinations are the ones the RTL executes: src1 and src2
        // each in ABUF or WBUF, dst ACCUM, and both operands in WBUF only with
        // a single K tile. The RTL rejects every other combination when the
        // MATMUL is issued (UNSUPPORTED_OP, fault code 6; test_sva_scenarios
        // checks that), so it cannot be a vector case.
        if (s.src1_buf > 1 || s.src2_buf > 1 || s.dst_buf != 2 ||
            (s.src1_buf == 1 && s.src2_buf == 1 && s.k != 1))
          bad_file(c.name + ": MATMUL buffer combination is not gated (the RTL rejects it "
                            "with UNSUPPORTED_OP, fault code 6)");
        const uint64_t a_rows = 16ull * s.m * s.k;
        const uint64_t b_rows = 16ull * s.k * s.n;
        const uint64_t d_rows = 64ull * s.m * s.n;
        if (s.src1_off + a_rows > kRows[s.src1_buf] || s.src2_off + b_rows > kRows[s.src2_buf] ||
            s.dst_off + d_rows > kRows[2])
          bad_file(c.name + ": MATMUL span outside its SRAM");
        s.payload = pos;
        need(size_t(d_rows) * 16, "MATMUL expected result");
        pos += size_t(d_rows) * 16;
        ++c.matmuls;
      } else {
        bad_file(c.name + ": unknown step kind");
      }
      c.steps.push_back(s);
    }
    if (c.steps.back().kind != kStepMatmul) bad_file(c.name + ": case does not end with a MATMUL");
    if (kDramDataBase + dram_bytes > kDramBytes) bad_file(c.name + ": LOAD payloads exceed DRAM");
    cases.push_back(std::move(c));
  }
  if (pos != d.size()) bad_file("trailing bytes after the last case");
  return cases;
}

// Stateless junk (murmur3 finalizer): no RNG object, same on every platform.
uint32_t junk_word(uint32_t case_idx, uint32_t buf, uint32_t word) {
  uint32_t h = case_idx * 0x9E3779B1u + buf * 0x85EBCA77u + word * 0xC2B2AE3Du + 0x27D4EB2Fu;
  h ^= h >> 16; h *= 0x85EBCA6Bu;
  h ^= h >> 13; h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h;
}

struct CaseRun {
  const std::vector<uint8_t>& file;
  const Case& c;
  Sim sim;
  std::vector<uint32_t> shadow[3];
  int mismatches_printed = 0;
  uint64_t bad_words = 0;   // over the checks made as each MATMUL retires
  uint64_t last_bad = 0;    // ... and in the most recent of those checks
  std::vector<std::string> errors;

  CaseRun(const std::vector<uint8_t>& f, const Case& cs) : file(f), c(cs) {}

  uint32_t* dut_row(int buf, uint32_t row) {
    return &(*tbutil::sram_row_ptr(sim.dut.get(), buf, int(row)))[0];
  }

  void fill_junk(uint32_t case_idx) {
    for (int buf = 0; buf < 3; ++buf) {
      shadow[buf].resize(size_t(kRows[buf]) * 4);
      for (uint32_t row = 0; row < kRows[buf]; ++row) {
        uint32_t* p = dut_row(buf, row);
        for (uint32_t w = 0; w < 4; ++w) {
          const uint32_t v = junk_word(case_idx, uint32_t(buf), row * 4 + w);
          p[w] = v;
          shadow[buf][size_t(row) * 4 + w] = v;
        }
      }
    }
  }

  // Copy file bytes into the shadow of `buf` starting at SRAM row `off`.
  void shadow_write(int buf, uint32_t off, size_t payload, size_t words) {
    for (size_t i = 0; i < words; ++i)
      shadow[buf][size_t(off) * 4 + i] = rd32(file, payload + i * 4);
  }

  // Compare all three SRAMs with the shadow and return the number of words
  // that differ. `mm` is the MATMUL that just retired (nullptr for the final
  // check); it only names a mismatch. `count` adds to the summary totals.
  uint64_t compare(const char* when, int step_idx, const Step* mm, Totals& t,
                   bool report, bool count) {
    uint64_t bad = 0;
    for (int buf = 0; buf < 3; ++buf) {
      for (uint32_t row = 0; row < kRows[buf]; ++row) {
        const uint32_t* p = dut_row(buf, row);
        for (uint32_t w = 0; w < 4; ++w) {
          const size_t word = size_t(row) * 4 + w;
          const uint32_t exp = shadow[buf][word];
          if (p[w] == exp) continue;
          ++bad;
          if (!report || mismatches_printed >= kMaxReportedMismatches) continue;
          ++mismatches_printed;
          const size_t span_lo = mm ? size_t(mm->dst_off) * 4 : 0;
          const size_t span_n = mm ? size_t(256) * mm->m * mm->n : 0;
          if (buf == 2 && mm && word >= span_lo && word < span_lo + span_n) {
            const size_t e = word - span_lo;
            std::fprintf(stderr,
                         "  %s step %d MATMUL m=%u n=%u k=%u flags=%u src1=%s src2=%s offs=%u/%u/%u: "
                         "C[%zu][%zu] got=%d exp=%d\n",
                         when, step_idx, mm->m, mm->n, mm->k, mm->flags, kBufName[mm->src1_buf],
                         kBufName[mm->src2_buf],
                         mm->src1_off, mm->src2_off, mm->dst_off,
                         e / (16u * mm->n), e % (16u * mm->n), int32_t(p[w]), int32_t(exp));
          } else {
            std::fprintf(stderr,
                         "  %s step %d: %s row %u word %u (not a result element of this "
                         "step) differs from the expected image: got=0x%08x exp=0x%08x\n",
                         when, step_idx, kBufName[buf], row, w, p[w], exp);
          }
        }
      }
    }
    if (!count) return bad;
    if (mm) {
      const uint64_t span = 256ull * mm->m * mm->n;
      t.result_elements += span;
      t.guard_words += 4ull * (kRows[0] + kRows[1] + kRows[2]) - span;
    } else {
      t.guard_words += 4ull * (kRows[0] + kRows[1] + kRows[2]);
    }
    return bad;
  }

  bool run(uint32_t case_idx, Totals& t) {
    fill_junk(case_idx);

    // Program: LOAD = SET_ADDR + LOAD + SYNC(dma); MATMUL = CONFIG_TILE +
    // MATMUL + SYNC(systolic). Timeout is 4x the nominal schedule.
    std::vector<uint64_t> prog;
    size_t dram_pos = kDramDataBase;
    uint64_t budget = 50000;
    int reg = 0;
    for (const Step& s : c.steps) {
      if (s.kind == kStepLoad) {
        sim.dram.write_bytes(dram_pos, file.data() + s.payload, size_t(s.rows) * 16);
        append_load_sync(prog, reg, dram_pos, int(s.buf), int(s.off), int(s.rows));
        reg = (reg + 1) & 3;
        dram_pos += size_t(s.rows) * 16;
        budget += 8ull * s.rows + 400;
      } else {
        prog.push_back(insn::CONFIG_TILE(int(s.m), int(s.n), int(s.k)) |
                       (uint64_t(s.m_exact) << 16));
        prog.push_back(insn::MATMUL(int(s.src1_buf), int(s.src1_off), int(s.src2_buf),
                                    int(s.src2_off), int(s.dst_buf), int(s.dst_off), 0,
                                    int(s.flags)));
        prog.push_back(insn::SYNC(0b010));
        budget += 4ull * s.m * s.n * (200 + 17ull * s.k) + 400;
      }
    }
    prog.push_back(insn::HALT());
    sim.load_program(prog);

    auto* dut = sim.dut.get();
    dut->start = 1;
    tick(dut, sim.dram);
    dut->start = 0;

    size_t next_step = 0;   // first step not yet reflected in the shadow
    int retired = 0;        // MATMULs seen returning to idle
    bool prev_busy = false;
    bool halted = false;
    for (uint64_t cycle = 0; cycle < budget; ++cycle) {
      tick(dut, sim.dram);
      ++t.cycles;
      const bool busy = dut->rootp->taccel_top__DOT__u_systolic__DOT__state != kStIdle;
      if (prev_busy && !busy) {
        ++retired;
        if (retired > c.matmuls) {
          errors.push_back("systolic controller ran more MATMULs than the program holds");
          break;
        }
        // Everything up to and including this MATMUL has now executed (each
        // LOAD is followed by SYNC, and nothing after the MATMUL has started).
        const Step* mm = nullptr;
        int mm_idx = -1;
        while (next_step < c.steps.size() && !mm) {
          const Step& s = c.steps[next_step];
          if (s.kind == kStepLoad) {
            shadow_write(int(s.buf), s.off, s.payload, size_t(s.rows) * 4);
          } else {
            shadow_write(2, s.dst_off, s.payload, size_t(256) * s.m * s.n);
            mm = &s;
            mm_idx = int(next_step);
          }
          ++next_step;
        }
        last_bad = compare("after", mm_idx, mm, t, true, true);
        bad_words += last_bad;
      }
      prev_busy = busy;
      if (dut->done || dut->fault) {
        halted = true;
        break;
      }
    }

    if (!halted && errors.empty())
      errors.push_back("timeout: no HALT within " + std::to_string(budget) + " cycles");
    if (dut->fault)
      errors.push_back("fault raised, fault_code=" + std::to_string(int(dut->fault_code)));
    else if (halted && (!dut->done || dut->fault_code != 0))
      errors.push_back("did not halt cleanly");
    if (retired != c.matmuls)
      errors.push_back("only " + std::to_string(retired) + " of " + std::to_string(c.matmuls) +
                       " MATMULs retired");
    else if (halted) {
      // Nothing may move between the last MATMUL retiring and HALT.
      const int last_idx = int(c.steps.size()) - 1;
      const uint64_t bad_final = compare("at HALT", last_idx, nullptr, t, false, true);
      if (bad_final != last_bad) {
        compare("at HALT", last_idx, nullptr, t, true, false);
        errors.push_back("SRAM image changed after the last MATMUL retired: " +
                         std::to_string(bad_final) + " mismatching words at HALT");
      }
    }
    if (bad_words)
      errors.push_back(std::to_string(bad_words) +
                       " mismatching SRAM words in the checks after each MATMUL");
    return errors.empty();
  }
};

int run(const std::string& path, bool partial, bool keep_going) {
  const std::vector<uint8_t> file = read_file(path);
  const std::vector<Case> cases = parse(file);

  Totals t;
  int reported = 0;
  bool aborted = false;
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const Case& c = cases[ci];
    CaseRun r(file, c);
    const bool ok = r.run(uint32_t(ci), t);
    ++t.cases;
    t.matmuls += uint64_t(c.matmuls);
    if (c.matmuls > 1) ++t.multi_matmul_cases;
    for (const Step& s : c.steps) {
      if (s.kind != kStepMatmul) {
        ++t.loads;
        continue;
      }
      t.min_m = std::min(t.min_m, s.m); t.max_m = std::max(t.max_m, s.m);
      t.min_n = std::min(t.min_n, s.n); t.max_n = std::max(t.max_n, s.n);
      t.min_k = std::min(t.min_k, s.k); t.max_k = std::max(t.max_k, s.k);
      t.accumulate += s.flags;
      t.src2_abuf += (s.src2_buf == 0);
      t.src1_wbuf_src2_abuf += (s.src1_buf == 1 && s.src2_buf == 0);
      t.src1_wbuf_src2_wbuf += (s.src1_buf == 1 && s.src2_buf == 1);
      t.m_exact += (s.m_exact != 0);
    }
    if (ok) continue;
    ++t.failed;
    if (reported < kMaxReportedCases || keep_going) {
      ++reported;
      for (const std::string& e : r.errors)
        std::fprintf(stderr, "FAIL: %s \xe2\x80\x94 %s\n", c.name.c_str(), e.c_str());
    }
    if (!keep_going && t.failed >= uint64_t(kMaxFailedCases)) {
      aborted = true;
      break;
    }
  }

  std::printf("\nmatmul vectors: %llu cases, %llu MATMULs, %llu LOADs, %llu sim cycles\n",
              (unsigned long long)t.cases, (unsigned long long)t.matmuls,
              (unsigned long long)t.loads, (unsigned long long)t.cycles);
  std::printf("  compared exactly: %llu INT32 result elements + %llu guard words "
              "(rest of ACCUM, all of ABUF/WBUF)\n",
              (unsigned long long)t.result_elements, (unsigned long long)t.guard_words);
  std::printf("  tile counts: m %u..%u, n %u..%u, k %u..%u; accumulate=%llu, src2=ABUF=%llu, "
              "m_exact!=0: %llu, multi-MATMUL programs=%llu\n",
              t.min_m, t.max_m, t.min_n, t.max_n, t.min_k, t.max_k,
              (unsigned long long)t.accumulate, (unsigned long long)t.src2_abuf,
              (unsigned long long)t.m_exact, (unsigned long long)t.multi_matmul_cases);
  std::printf("  src1=WBUF: %llu with src2=ABUF, %llu with src2=WBUF (one K tile)\n",
              (unsigned long long)t.src1_wbuf_src2_abuf,
              (unsigned long long)t.src1_wbuf_src2_wbuf);

  bool ok = (t.failed == 0) && !aborted && t.cases == cases.size() && t.cases > 0 &&
            t.matmuls > 0 && t.result_elements > 0;
  if (aborted)
    std::fprintf(stderr, "FAIL: matmul_vectors \xe2\x80\x94 stopped after %d failing cases "
                 "(%zu of %zu cases run)\n", kMaxFailedCases, size_t(t.cases), cases.size());
  if (!partial) {
    // The gate must cover the legal range: smallest and largest tile count of
    // every dimension, both flag values, both src2 read paths, src1 in WBUF
    // with either src2 buffer, and programs with several MATMULs.
    const bool full = t.cases >= kMinGateCases &&
                      t.min_m == 1 && t.max_m == 64 && t.min_n == 1 && t.max_n == 64 &&
                      t.min_k == 1 && t.max_k == 512 &&
                      t.accumulate > 0 && t.accumulate < t.matmuls &&
                      t.src2_abuf > 0 && t.src2_abuf < t.matmuls && t.multi_matmul_cases > 0 &&
                      t.src1_wbuf_src2_abuf > 0 && t.src1_wbuf_src2_wbuf > 0;
    if (!full && !aborted) {
      std::fprintf(stderr, "FAIL: matmul_vectors \xe2\x80\x94 incomplete MATMUL coverage "
                   "(use --partial for a reproducer file)\n");
      ok = false;
    }
  }
  std::printf("%llu / %llu MATMUL vector cases passed\n",
              (unsigned long long)(t.cases - t.failed), (unsigned long long)cases.size());
  return ok ? 0 : 1;
}

}  // namespace mmvec

}  // namespace

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);

  if (argc >= 2 && std::string(argv[1]) == "--vectors") {
    bool partial = false;
    bool keep_going = false;
    bool usage = (argc < 3);
    for (int i = 3; i < argc; ++i) {
      const std::string opt = argv[i];
      if (opt == "--partial") partial = true;
      else if (opt == "--keep-going") keep_going = true;
      else usage = true;
    }
    if (usage) {
      std::fprintf(stderr, "usage: %s --vectors FILE [--partial] [--keep-going]\n", argv[0]);
      return 2;
    }
    return mmvec::run(argv[2], partial, keep_going);
  }

  test_matmul_identity_schedule();
  test_matmul_accumulate_flag();
  test_matmul_signed_extremes();
  test_matmul_random_regression();
  test_matmul_k4_boundary_stress();
  test_matmul_multitile_2x2x2();
  test_ksplit_accumulate_diagnostic();

  std::printf("\n%d / %d tests passed\n", tests_pass, tests_run);
  return (tests_pass == tests_run) ? 0 : 1;
}
