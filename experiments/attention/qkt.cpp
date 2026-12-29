#include <algorithm>
// Isolate the chained array and controller with one-cycle SRAM reads.
// Each group starts with Q and K^T in SRAM. No compiler, DMA or SFU costs.
#include "Vsystolic_controller.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
using namespace std;
const int H = 12, D = 64;
void check(bool pass) {
  if (!pass)
    throw runtime_error("validation failed");
}
void simulate(int N, int group, bool exact, unsigned seed) {
  mt19937 rng(seed);
  vector<int8_t> Q(H * D), K(H * D * N);
  for (auto &x : Q)
    x = int(rng() % 255) - 127;
  for (auto &x : K)
    x = int(rng() % 255) - 127;
  Vsystolic_controller m;
  m.clk = 0;
  m.rst_n = 0;
  m.dispatch = 0;
  m.src1_buf = 0;
  m.src2_buf = 1;
  m.dst_buf = 2;
  m.src1_off = m.src2_off = m.dst_off = m.flags_accumulate = 0;
  m.tile_m = 0;
  m.tile_n = N / 16 - 1;
  m.tile_k = 0;
  m.eval();
  m.clk = 1;
  m.eval();
  m.clk = 0;
  m.eval();
  m.rst_n = 1;
  int phases[8] = {}, busy = 0, writes = 0, correct = 0;
  for (int h0 = 0; h0 < H; h0 += group) {
    int g = min(H - h0, group), d = g * D;
    check(d * N <= 262144 && 16 * N * 4 <= 65536);
    vector<int8_t> a(16 * d, 0);
    for (int r = 0; r < g; r++)
      memcpy(&a[r * d + r * D], &Q[(h0 + r) * D], D);
    vector<int32_t> out(16 * N);
    vector<int> written(16 * N / 4, 0);
    m.tile_k = d / 16 - 1;
    int active_rows = exact ? g : 16;
    m.pilot_rows = active_rows % 16;
    if (exact)
      for (int i = g * d; i < 16 * d; i++)
        a[i] = int((37 * i) % 253) - 126; // padded bytes are arbitrary
    fill(out.begin(), out.end(), 0x11223344);
    m.dispatch = 1;
    m.eval();
    m.clk = 1;
    m.eval();
    m.clk = 0;
    m.dispatch = 0;
    m.pilot_rows = 15;
    m.eval();
    check(m.sys_busy);
    while (m.sys_busy) {
      check(++busy < 500000);
      phases[m.obs_phase]++;
      int b = m.sram_b_en ? m.sram_b_row * 16 : -1;
      int w = m.sram_w_en ? m.sram_w_row * 16 : -1;
      if (m.sram_a_en) {
        check(m.sram_a_we && m.sram_a_buf == 2 && !m.obs_a_preclear);
        check(written.at(m.sram_a_row)++ == 0);
        memcpy(&out[4 * m.sram_a_row], &m.sram_a_wdata[0], 16);
        writes++;
      }
      m.clk = 1;
      m.eval();
      if (b >= 0) {
        check(b + 16 <= 16 * d);
        memcpy(&m.sram_b_rdata[0], &a[b], 16);
      }
      if (w >= 0) {
        check(w + 16 <= d * N);
        memcpy(&m.sram_w_rdata[0], &K[h0 * D * N + w], 16);
      }
      m.clk = 0;
      m.eval();
    }
    for (int i = 0; i < 16 * N / 4; i++)
      check(written[i] == int(i < active_rows * N / 4));
    for (int r = 0; r < 16; r++)
      for (int j = 0; j < N; j++) {
        int32_t ref = 0;
        if (r < g) {
          for (int i = 0; i < D; i++)
            ref +=
                int(Q[(h0 + r) * D + i]) * int(K[((h0 + r) * D + i) * N + j]);
          correct++;
        }
        check(out[r * N + j] == (r < active_rows ? ref : 0x11223344));
      }
  }
  check(correct == N * H);
  printf(
      "seed=%u live_only=%d N=%d group_limit=%d launches=%d busy=%d prime=%d "
      "feed=%d pause=%d flush=%d drain=%d write_bytes=%d exact_scores=%d\n",
      seed, int(exact), N, group, (H + group - 1) / group, busy, phases[1],
      phases[2], phases[3], phases[4], phases[5], writes * 16, correct);
  m.final();
}
int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  for (unsigned seed : {103u, 508u, 47u})
    for (int n : {256, 512, 528, 768})
      for (bool exact : {false, true}) {
        simulate(n, 1, exact, seed);
        simulate(n, min(H, 262144 / (D * n)), exact, seed);
      }
}
