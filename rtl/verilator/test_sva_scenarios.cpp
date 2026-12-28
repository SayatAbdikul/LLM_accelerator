// test_sva_scenarios: directed programs for the simulation-only assertions in
// rtl/common/src/assertions/taccel_sva.sv.
//
// The other taccel_top benches leave several assertion antecedents unreached:
// their AXI backpressure sits behind a C++ protocol checker that exits first,
// they stop clocking on the first cycle of done/fault (so nothing that is
// checked one clock later is ever evaluated), and none of them issues a second
// instruction behind a busy STORE. The scenarios here do exactly that. The
// bench has no expected-value checks of its own beyond "halts cleanly" or
// "faults with code N": the assertions are the checkers, and a failed
// assertion stops the process with a non-zero exit status.
//
// usage: Vtaccel_top all                       every scenario at AXI latency 1..4 and
//                                              the MATMUL operand-buffer matrix;
//                                              exit 1 on a mismatch
//        Vtaccel_top <scenario> [latency [variant]] [+plusargs]
//                                              one scenario; prints its end state
//        Vtaccel_top mm:<bufs>:<k>:<flags> [latency] [+plusargs]
//                                              one MATMUL of the matrix: <bufs> is
//                                              src1, src2, dst as letters A/W/C/3
//                                              (e.g. mm:WWC:2:0), <k> K tiles
//        Vtaccel_top loadt:<cols_log2>:<xfer_len> [latency] [+plusargs]
//                                              one transposed LOAD of any geometry
// Two programs the RTL used to mis-execute silently are part of `all` with the
// fault they must end in: wbuf_double (MATMUL with both operands in WBUF and
// more than one K tile; an assertion used to stop it on a_wbuf_portb_exclusive)
// and loadt_short (transposed LOAD shorter than one stripe; used to stop on
// a_dma_ar_inside_window, and to run forever without assertions). Both now end
// in UNSUPPORTED_OP (fault code 6), as do the other rejected MATMUL operand
// placements and transposed-LOAD geometries listed further down. To check that
// a binary has assertions switched on, run any scenario with +sva_selftest:
// a_selftest_canary must stop it.

#include "Vtaccel_top.h"
#include "verilated.h"
#include "testbench.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using tbutil::SimHarness;

namespace {

constexpr int ABUF = 0, WBUF = 1, ACCUM = 2;

// Deterministic backpressure on top of the stock always-ready slave model:
// every new ARVALID / AWVALID / W beat is held off for a fixed number of
// cycles. The slave model is shown VALID=0 while the channel is held, so it
// neither latches the request nor consumes the beat.
struct Stall {
    int ar = 0, aw = 0, w = 0;
    int ar_left = -1, aw_left = -1, w_left = -1;   // -1: no request pending
    // Statistics over accepted read-address requests (for reproducer output).
    unsigned long n_ar = 0, ar_beats = 0;
    unsigned long long ar_max_end = 0;
};

void tick_stall(Vtaccel_top* d, AXI4SlaveModel& m, Stall& st, int latency) {
    d->clk = 0;
    d->eval();

    bool hold_ar = false, hold_aw = false, hold_w = false;
    if (d->m_axi_ar_valid) {
        if (st.ar_left < 0) st.ar_left = st.ar;
        if (st.ar_left > 0) { hold_ar = true; --st.ar_left; }
    }
    if (d->m_axi_aw_valid) {
        if (st.aw_left < 0) st.aw_left = st.aw;
        if (st.aw_left > 0) { hold_aw = true; --st.aw_left; }
    }
    if (d->m_axi_w_valid) {
        if (st.w_left < 0) st.w_left = st.w;
        if (st.w_left > 0) { hold_w = true; --st.w_left; }
    }

    const auto arv = d->m_axi_ar_valid, awv = d->m_axi_aw_valid, wv = d->m_axi_w_valid;
    if (hold_ar) d->m_axi_ar_valid = 0;
    if (hold_aw) d->m_axi_aw_valid = 0;
    if (hold_w)  d->m_axi_w_valid  = 0;
    m.tick(d, latency);
    d->m_axi_ar_valid = arv;
    d->m_axi_aw_valid = awv;
    d->m_axi_w_valid  = wv;
    if (hold_ar) d->m_axi_ar_ready = 0;
    if (hold_aw) d->m_axi_aw_ready = 0;
    if (hold_w)  d->m_axi_w_ready  = 0;
    d->eval();

    // A handshake completes at this edge: the next VALID is a new request.
    if (arv && d->m_axi_ar_ready) {
        st.ar_left = -1;
        ++st.n_ar;
        st.ar_beats += unsigned(d->m_axi_ar_len) + 1u;
        const unsigned long long end = (unsigned long long)d->m_axi_ar_addr +
                                       16ull * (unsigned(d->m_axi_ar_len) + 1u);
        if (end > st.ar_max_end) st.ar_max_end = end;
    }
    if (awv && d->m_axi_aw_ready) st.aw_left = -1;
    if (wv  && d->m_axi_w_ready)  st.w_left  = -1;

    d->clk = 1;
    d->eval();
}

struct Scenario {
    const char* name;
    std::vector<uint64_t> prog;
    Stall stall;
    int post_ticks;     // extra clocks after done/fault (post-terminal checks)
    int timeout;
};

std::vector<uint64_t> addr(int reg, uint32_t lo) {
    return { insn::SET_ADDR_LO(reg, lo), insn::SET_ADDR_HI(reg, 0) };
}

std::vector<uint64_t> cat(std::initializer_list<std::vector<uint64_t>> parts) {
    std::vector<uint64_t> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

// ---------------------------------------------------------------------------
// Transposed LOAD geometry (dma_engine D_DISPATCH_CHECK). The stripe loop moves
// whole stripes of 16 input rows x C bytes, C = 16 << cols_log2 <= 64, i.e.
// S = 16 << cols_log2 beats per stripe. A length that is not a multiple of S,
// or C > 64, must end in UNSUPPORTED_OP (6) before the first DRAM read; the
// golden model accepts any xfer_len that is a multiple of 1 << cols_log2 (see
// software/docs/isa_spec.md). xfer_len = 0 stays a no-op.
// Each program is LOAD_T; SYNC; STORE of ABUF rows 0..63 to DRAM 0xB0000.
// ---------------------------------------------------------------------------
struct LoadTRow { const char* name; int cols_log2, xfer_len, exp; };
const LoadTRow kLoadT[] = {
    // C = 16: one stripe is 16 beats
    {"loadt_c16_one",    0, 1,   6}, {"loadt_c16_below",  0, 15,  6},
    {"loadt_c16_at",     0, 16,  0}, {"loadt_c16_above",  0, 17,  6},
    {"loadt_c16_1p5",    0, 24,  6}, {"loadt_c16_3",      0, 48,  0},
    // C = 32: one stripe is 32 beats
    {"loadt_c32_below",  1, 31,  6}, {"loadt_c32_at",     1, 32,  0},
    {"loadt_c32_above",  1, 33,  6}, {"loadt_c32_half",   1, 16,  6},
    {"loadt_c32_1p5",    1, 48,  6}, {"loadt_c32_2",      1, 64,  0},
    // C = 64: one stripe is 64 beats
    {"loadt_c64_below",  2, 63,  6}, {"loadt_c64_at",     2, 64,  0},
    {"loadt_c64_above",  2, 65,  6}, {"loadt_c64_half",   2, 32,  6},
    {"loadt_c64_2",      2, 128, 0},
    // C >= 128 does not fit the 64-column stripe buffer, whatever the length
    {"loadt_c128_at",    3, 128, 6}, {"loadt_c128_2",     3, 256, 6},
    {"loadt_c128_below", 3, 127, 6}, {"loadt_c256_at",    4, 256, 6},
    {"loadt_cmax",      15, 16,  6},
    // xfer_len = 0 is a no-op for every cols_log2
    {"loadt_c16_zero",   0, 0,   0}, {"loadt_c128_zero",  3, 0,   0},
};

// ---------------------------------------------------------------------------
// MATMUL operand placement (control_unit, checked when the MATMUL is issued).
// One row per (src1, src2, dst) buffer combination, letters A = ABUF,
// W = WBUF, C = ACCUM, 3 = reserved buffer id; expected end state with one K
// tile and with two K tiles (0 = clean halt, N = fault code). Each row runs
// with flags=0 and flags=1 (accumulate). The values the supported rows compute
// are checked by test_systolic_vectors; here only the end state is.
//   * supported: both operands in ABUF/WBUF, destination ACCUM; both operands
//     in WBUF only with a single K tile (src1 uses WBUF's one read port while
//     the next K tile is prefetched, which is when src2 streams through it)
//   * UNSUPPORTED_OP (6): an operand in ACCUM, a destination outside ACCUM,
//     both operands in WBUF with more than one K tile
//   * BAD_BUF (5): reserved buffer id, ahead of the checks above
// ---------------------------------------------------------------------------
struct MatmulRow { const char* bufs; int exp_k1, exp_k2; };
const MatmulRow kMatmulMatrix[] = {
    {"AAC", 0, 0}, {"AWC", 0, 0}, {"WAC", 0, 0}, {"WWC", 0, 6},
    {"AAA", 6, 6}, {"AAW", 6, 6}, {"AWA", 6, 6}, {"AWW", 6, 6},
    {"WAA", 6, 6}, {"WAW", 6, 6}, {"WWA", 6, 6}, {"WWW", 6, 6},
    {"CAA", 6, 6}, {"CAW", 6, 6}, {"CAC", 6, 6}, {"CWA", 6, 6}, {"CWW", 6, 6},
    {"CWC", 6, 6}, {"CCA", 6, 6}, {"CCW", 6, 6}, {"CCC", 6, 6},
    {"ACA", 6, 6}, {"ACW", 6, 6}, {"ACC", 6, 6}, {"WCA", 6, 6}, {"WCW", 6, 6},
    {"WCC", 6, 6},
    {"3WC", 5, 5}, {"A3C", 5, 5}, {"AW3", 5, 5}, {"3CA", 5, 5}, {"WW3", 5, 5},
    {"333", 5, 5},
};

int buf_of(char letter) {
    switch (letter) {
        case 'A': return ABUF;
        case 'W': return WBUF;
        case 'C': return ACCUM;
        case '3': return 3;
        default:  return -1;
    }
}

// CONFIG_TILE(1, 1, k); MATMUL; SYNC; HALT. The three spans are disjoint row
// ranges, so they do not overlap when two of them share a buffer.
Scenario matmul_scenario(const char* name, const char* bufs, int k_tiles, int flags) {
    using namespace insn;
    return {name, { CONFIG_TILE(1, 1, k_tiles),
        MATMUL(buf_of(bufs[0]), 0, buf_of(bufs[1]), 64, buf_of(bufs[2]), 512, 0, flags),
        SYNC(2), HALT() }, Stall{}, 8, 20000};
}

Scenario loadt_scenario(const char* name, int cols_log2, int xfer_len) {
    using namespace insn;
    return {name, cat({ addr(0, 0x10000), addr(1, 0xB0000),
        { LOAD_T(ABUF, 0, xfer_len, 0, 0x100, cols_log2), SYNC(1),
          STORE(ABUF, 0, 64, 1, 0), SYNC(1), HALT() }}), Stall{}, 8, 200000};
}

std::vector<Scenario> scenarios(int variant) {
    using namespace insn;
    std::vector<Scenario> s;

    // 300-beat LOAD and STORE whose first burst ends exactly on a 4 KiB page
    // boundary, with AR / AW / per-beat W backpressure.
    s.push_back({"stall_xfer", cat({
        addr(0, 0x20F00), addr(1, 0x80FE0),
        { LOAD(ABUF, 0, 300, 0, 0), SYNC(1),
          STORE(ABUF, 0, 300, 1, 0), SYNC(1), NOP(), HALT() }}),
        Stall{3, 2, 2}, 8, 200000});

    // Same transfers, no backpressure (reference for the stall scenario).
    s.push_back({"plain_xfer", cat({
        addr(0, 0x20F00), addr(1, 0x80FE0),
        { LOAD(ABUF, 0, 300, 0, 0), SYNC(1),
          STORE(ABUF, 0, 300, 1, 0), SYNC(1), NOP(), HALT() }}),
        Stall{}, 8, 200000});

    // Terminal states followed by extra clocks.
    s.push_back({"done_post",  { NOP(), HALT() }, Stall{}, 8, 5000});
    s.push_back({"fault_post", { R_TYPE(0x1C, 0, 0, 0, 0, 0, 0, 0, 0), HALT() }, Stall{}, 8, 5000});

    // DMA faults: transfer beyond DRAM_SIZE (16 MiB), and beyond ABUF.
    s.push_back({"dma_dram_oob", cat({ addr(0, 0xFFFF00),
        { LOAD(ABUF, 0, 32, 0, 0), SYNC(1), HALT() }}), Stall{}, 8, 20000});
    s.push_back({"dma_sram_oob", cat({ addr(0, 0x10000),
        { LOAD(ABUF, 8190, 4, 0, 0), SYNC(1), HALT() }}), Stall{}, 8, 20000});

    // Systolic faults: src1 row out of range (early), ACCUM drain out of
    // range (late; followed by a long SET_SCALE train). `variant` moves the
    // destination up one row at a time, which moves the faulting cycle by one
    // drain step, so that some variant puts the fault in an ISSUE cycle.
    s.push_back({"sys_oob", { CONFIG_TILE(1, 1, 1),
        MATMUL(ABUF, 8192, WBUF, 0, ACCUM, 0, 0), SYNC(2), HALT() }, Stall{}, 8, 20000});
    {
        std::vector<uint64_t> p = { CONFIG_TILE(1, 1, 1), MATMUL(ABUF, 0, WBUF, 0, ACCUM, 4090 - variant, 0) };
        for (int i = 0; i < 400; ++i) p.push_back(SET_SCALE(0, 0x3C00));
        p.push_back(HALT());
        s.push_back({"sys_dst_oob", p, Stall{}, 8, 50000});
    }

    // Engine scheduling.
    s.push_back({"load_load", cat({ addr(0, 0x10000),
        { LOAD(ABUF, 0, 64, 0, 0x100), LOAD(WBUF, 0, 64, 0, 0x200), SYNC(1), HALT() }}),
        Stall{}, 8, 50000});
    s.push_back({"load_helper", cat({ addr(0, 0x10000),
        { LOAD(ABUF, 0, 64, 0, 0x100), BUF_COPY(WBUF, 0, WBUF, 1000, 8, 0), SYNC(1), HALT() }}),
        Stall{}, 8, 50000});
    s.push_back({"load_sfu", cat({ addr(0, 0x10000),
        { CONFIG_TILE(1, 1, 1), LOAD(WBUF, 0, 64, 0, 0x100),
          R_TYPE(0x19, ABUF, 0, ABUF, 64, ABUF, 128, 0, 1), SYNC(5), HALT() }}),
        Stall{}, 8, 200000});
    s.push_back({"sfu_helper", { CONFIG_TILE(1, 1, 1),
        R_TYPE(0x19, ABUF, 0, ABUF, 64, ABUF, 128, 0, 1),
        BUF_COPY(WBUF, 0, WBUF, 1000, 8, 0), SYNC(4), HALT() }, Stall{}, 8, 200000});
    s.push_back({"matmul_load", cat({ addr(0, 0x10000),
        { CONFIG_TILE(1, 1, 1), MATMUL(ABUF, 0, WBUF, 0, ACCUM, 0, 0),
          LOAD(WBUF, 512, 64, 0, 0x100), SYNC(3), HALT() }}), Stall{}, 8, 50000});
    s.push_back({"matmul_matmul", { CONFIG_TILE(1, 1, 1),
        MATMUL(ABUF, 0, WBUF, 0, ACCUM, 0, 0), MATMUL(ABUF, 16, WBUF, 16, ACCUM, 64, 0),
        SYNC(2), HALT() }, Stall{}, 8, 50000});

    // The same pairs behind a STORE: a STORE leaves the read channel free, so
    // the next instruction is fetched and reaches ISSUE while the DMA is busy
    // (behind a LOAD the fetch itself waits for the read channel).
    s.push_back({"store_store", cat({ addr(1, 0x80000),
        { STORE(ABUF, 0, 64, 1, 0), STORE(ABUF, 64, 64, 1, 0x100), SYNC(1), HALT() }}),
        Stall{}, 8, 50000});
    s.push_back({"store_helper", cat({ addr(1, 0x80000),
        { STORE(ABUF, 0, 64, 1, 0), BUF_COPY(WBUF, 0, WBUF, 1000, 8, 0), SYNC(1), HALT() }}),
        Stall{}, 8, 50000});
    s.push_back({"store_sfu", cat({ addr(1, 0x80000),
        { CONFIG_TILE(1, 1, 1), STORE(WBUF, 0, 64, 1, 0),
          R_TYPE(0x19, ABUF, 0, ABUF, 64, ABUF, 128, 0, 1), SYNC(5), HALT() }}),
        Stall{}, 8, 200000});

    // Transposed LOAD, well formed: 2 stripes of C=16 beats.
    s.push_back({"loadt_ok", cat({ addr(0, 0x10000),
        { LOAD_T(ABUF, 0, 32, 0, 0x100, 0), SYNC(1), HALT() }}), Stall{}, 8, 50000});

    // STORE only (AW/W checks without a preceding LOAD), ending on a page edge.
    s.push_back({"store_only", cat({ addr(1, 0x80FE0),
        { STORE(ABUF, 0, 300, 1, 0), SYNC(1), HALT() }}), Stall{0, 2, 2}, 8, 200000});
    // STORE beyond DRAM_SIZE (16 MiB): must fault before any out-of-range AW.
    s.push_back({"store_dram_oob", cat({ addr(1, 0xFFFF00),
        { STORE(ABUF, 0, 32, 1, 0), SYNC(1), HALT() }}), Stall{}, 8, 20000});
    // DMA write (Port A) into ABUF while the systolic array reads its src2
    // operand from ABUF through Port S: same-cycle same-buffer collision.
    s.push_back({"collide", cat({ addr(0, 0x10000),
        { CONFIG_TILE(1, 1, 1), MATMUL(WBUF, 0, ABUF, 0, ACCUM, 0, 0),
          LOAD(ABUF, 512, 64, 0, 0x100), SYNC(3), HALT() }}), Stall{}, 8, 50000});
    // HALT after a LOAD without SYNC. (The fetch of HALT waits for the read
    // channel, so on the default build this HALT is issued with the DMA idle.)
    s.push_back({"halt_after_load", cat({ addr(0, 0x10000),
        { LOAD(ABUF, 0, 64, 0, 0x100), HALT() }}), Stall{}, 8, 50000});

    // MATMUL K=2 tiles with src1 in ABUF and src2 in WBUF; the product is
    // stored to DRAM 0xB0000 (reference for wbuf_double).
    s.push_back({"wbuf_ref", cat({ addr(0, 0x10000), addr(1, 0xB0000),
        { CONFIG_TILE(1, 1, 2),
          LOAD(ABUF, 0, 64, 0, 0), SYNC(1), LOAD(WBUF, 0, 64, 0, 0), SYNC(1),
          LOAD(WBUF, 64, 64, 0, 64), SYNC(1),
          MATMUL(ABUF, 0, WBUF, 64, ACCUM, 0, 0), SYNC(2),
          STORE(ACCUM, 0, 64, 1, 0), SYNC(1), HALT() }}), Stall{}, 8, 50000});

    // HALT issued while the systolic array / the DMA is still busy, no SYNC:
    // HALT is an implicit full barrier and must wait in ISSUE until the engine
    // is idle (a_halt_waits_for_engines, a_done_implies_idle).
    s.push_back({"halt_busy_matmul", { CONFIG_TILE(1, 1, 1),
        MATMUL(ABUF, 0, WBUF, 0, ACCUM, 0, 0), HALT() }, Stall{}, 8, 50000});
    s.push_back({"halt_busy_store", cat({ addr(1, 0x80000),
        { STORE(ABUF, 0, 64, 1, 0), HALT() }}), Stall{}, 8, 50000});

    // ---- programs the RTL cannot execute: UNSUPPORTED_OP (fault code 6) ----
    // Same data and MATMUL as wbuf_ref, but src1 is the WBUF copy of the
    // first operand: src1 (shared Port B) and src2 (Port W) both use WBUF.
    // With two K tiles the src1 prefetch and the src2 stream need WBUF's one
    // read port in the same cycle, so the MATMUL is rejected when issued.
    s.push_back({"wbuf_double", cat({ addr(0, 0x10000), addr(1, 0xB0000),
        { CONFIG_TILE(1, 1, 2),
          LOAD(ABUF, 0, 64, 0, 0), SYNC(1), LOAD(WBUF, 0, 64, 0, 0), SYNC(1),
          LOAD(WBUF, 64, 64, 0, 64), SYNC(1),
          MATMUL(WBUF, 0, WBUF, 64, ACCUM, 0, 0), SYNC(2),
          STORE(ACCUM, 0, 64, 1, 0), SYNC(1), HALT() }}), Stall{}, 8, 50000});
    // Transposed LOAD whose length is shorter than one stripe (xfer_len < C).
    s.push_back({"loadt_short", cat({ addr(0, 0x10000),
        { LOAD_T(ABUF, 0, 8, 0, 0x100, 0), SYNC(1), HALT() }}), Stall{}, 8, 200000});

    // Transposed LOAD lengths below / at / above a stripe for every supported
    // C, and C beyond the stripe buffer.
    for (const LoadTRow& row : kLoadT)
        s.push_back(loadt_scenario(row.name, row.cols_log2, row.xfer_len));
    // The whole-transfer bounds checks keep their precedence over the
    // geometry check: a malformed transposed LOAD that also leaves DRAM
    // (24 beats from 0xFFFF00) or ABUF (8 beats from row 8190) reports that.
    s.push_back({"loadt_bad_dram_oob", cat({ addr(0, 0xFFFF00),
        { LOAD_T(ABUF, 0, 24, 0, 0, 0), SYNC(1), HALT() }}), Stall{}, 8, 20000});
    s.push_back({"loadt_bad_sram_oob", cat({ addr(0, 0x10000),
        { LOAD_T(ABUF, 8190, 8, 0, 0x100, 0), SYNC(1), HALT() }}), Stall{}, 8, 20000});
    // The transpose bit and the cols_log2 field mean nothing on a STORE, and
    // cols_log2 means nothing on a LOAD without the transpose bit: neither is
    // subject to the geometry check (8 beats, cols_log2 = 3).
    s.push_back({"store_transpose_bits", cat({ addr(1, 0xB0000),
        { STORE(ABUF, 0, 8, 1, 0) | (uint64_t(3) << 3) | uint64_t(1), SYNC(1), HALT() }}),
        Stall{}, 8, 20000});
    s.push_back({"load_cols_bits", cat({ addr(0, 0x10000),
        { LOAD(ABUF, 0, 8, 0, 0x100) | (uint64_t(3) << 3), SYNC(1), HALT() }}),
        Stall{}, 8, 20000});
    // MATMUL rejected while the DMA is still busy with a STORE (issued behind
    // it, no SYNC): the fault is raised at once, the MATMUL is never started.
    s.push_back({"store_matmul_rejected", cat({ addr(1, 0x80000),
        { CONFIG_TILE(1, 1, 2), STORE(ABUF, 0, 64, 1, 0),
          MATMUL(WBUF, 0, WBUF, 64, ACCUM, 0, 0), SYNC(3), HALT() }}), Stall{}, 8, 50000});
    // A MATMUL without CONFIG_TILE reports NO_CONFIG (4) whatever its buffers.
    s.push_back({"matmul_rejected_no_config",
        { MATMUL(ACCUM, 0, WBUF, 64, ABUF, 512, 0), SYNC(2), HALT() }, Stall{}, 8, 5000});
    return s;
}

// Expected end state: 0 = halts cleanly, N > 0 = faults with fault_code N.
int expected(const char* name) {
    static const struct { const char* name; int exp; } table[] = {
        {"fault_post", 1},
        {"dma_dram_oob", 2}, {"store_dram_oob", 2}, {"loadt_bad_dram_oob", 2},
        {"dma_sram_oob", 3}, {"sys_oob", 3}, {"sys_dst_oob", 3}, {"collide", 3},
        {"loadt_bad_sram_oob", 3},
        {"matmul_rejected_no_config", 4},
        {"wbuf_double", 6}, {"loadt_short", 6}, {"store_matmul_rejected", 6},
    };
    for (const auto& e : table)
        if (std::strcmp(e.name, name) == 0) return e.exp;
    for (const LoadTRow& row : kLoadT)
        if (std::strcmp(row.name, name) == 0) return row.exp;
    return 0;
}

// DRAM below this address holds only the program; the payload every scenario
// LOADs from starts here. An accepted AR that ends above it is a DMA read.
constexpr unsigned long long kDramPayloadBase = 0x10000;

// A transposed LOAD that must be rejected (UNSUPPORTED_OP) is rejected before
// its first DRAM read.
bool must_not_read_dram(const char* name, int exp) {
    return exp == 6 && std::strncmp(name, "loadt_", 6) == 0;
}

struct Result {
    bool done, fault, finished;
    int code, cycles;
    unsigned long long ar_max_end;   // highest end address of an accepted AR
};

Result run_scenario(Scenario sc, int latency) {
    SimHarness s;
    // Non-zero DRAM payload so stalled/stable data checks see real values.
    std::vector<uint8_t> pat = tbutil::make_pattern(0x90000, 0x5A);
    s.dram.write_bytes(0x10000, pat.data(), pat.size());
    s.load(sc.prog);
    Vtaccel_top* d = s.dut.get();

    d->start = 1;
    tick_stall(d, s.dram, sc.stall, latency);
    d->start = 0;
    int cycles = 1;
    while (!(d->done || d->fault) && cycles < sc.timeout) {
        tick_stall(d, s.dram, sc.stall, latency);
        ++cycles;
    }
    Result r{bool(d->done), bool(d->fault), bool(d->done || d->fault),
             int(d->fault_code), cycles, 0};
    // Keep clocking: the post-terminal rules are only checked on these edges.
    for (int i = 0; i < sc.post_ticks; ++i)
        tick_stall(d, s.dram, sc.stall, latency);
    uint32_t h = 2166136261u;   // FNV-1a over the 1 KiB result area
    for (size_t a = 0xB0000; a < 0xB0400; ++a) h = (h ^ s.dram.read_byte(a)) * 16777619u;
    std::printf("SCN %s end: done=%d fault=%d code=%d cycles=%d latency=%d "
                "ar_reqs=%lu ar_beats=%lu ar_max_end=0x%llx result_fnv=%08x%s\n",
                sc.name, int(r.done), int(r.fault), r.code, cycles, latency,
                sc.stall.n_ar, sc.stall.ar_beats, sc.stall.ar_max_end, h,
                r.finished ? "" : " TIMEOUT");
    std::fflush(stdout);
    r.ar_max_end = sc.stall.ar_max_end;
    return r;
}

bool as_expected(const Result& r, int exp) {
    if (exp == 0) return r.done && !r.fault && r.code == 0;
    return r.fault && !r.done && r.code == exp;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    const char* want = (argc > 1) ? argv[1] : "";
    int latency = 2;
    int variant = 0;
    if (argc > 2 && argv[2][0] != '+') latency = std::atoi(argv[2]);
    if (argc > 3 && argv[3][0] != '+') variant = std::atoi(argv[3]);

    if (std::strcmp(want, "all") == 0) {
        // Every scenario at four AXI latencies (and the timing variants of
        // sys_dst_oob); any assertion stops the process.
        int runs = 0, bad = 0;
        for (int v = 0; v < 8; ++v) {
            for (int lat = 1; lat <= 4; ++lat) {
                for (auto& sc : scenarios(v)) {
                    const int exp = expected(sc.name);
                    if (v > 0 && std::strcmp(sc.name, "sys_dst_oob") != 0) continue;
                    ++runs;
                    const Result r = run_scenario(sc, lat);
                    if (!as_expected(r, exp)) {
                        ++bad;
                        std::printf("FAIL: %s latency=%d variant=%d: expected %s%d\n", sc.name, lat, v,
                                    exp ? "fault code " : "clean halt ", exp);
                    } else if (must_not_read_dram(sc.name, exp) && r.ar_max_end > kDramPayloadBase) {
                        ++bad;
                        std::printf("FAIL: %s latency=%d: the rejected LOAD read DRAM (an AR ends "
                                    "at 0x%llx)\n", sc.name, lat, r.ar_max_end);
                    }
                }
            }
        }

        // MATMUL operand-buffer matrix: every row with one and with two K
        // tiles, overwrite and accumulate. The 27 combinations of the three
        // real buffers must each be listed exactly once.
        int real_rows = 0;
        bool seen[27] = {};
        for (const MatmulRow& row : kMatmulMatrix) {
            const int b0 = buf_of(row.bufs[0]), b1 = buf_of(row.bufs[1]), b2 = buf_of(row.bufs[2]);
            if (b0 < 0 || b1 < 0 || b2 < 0 || row.bufs[3] != '\0') {
                ++bad;
                std::printf("FAIL: matmul matrix: malformed row '%s'\n", row.bufs);
                continue;
            }
            if (b0 < 3 && b1 < 3 && b2 < 3) {
                const int idx = (b0 * 3 + b1) * 3 + b2;
                if (seen[idx]) {
                    ++bad;
                    std::printf("FAIL: matmul matrix: combination '%s' listed twice\n", row.bufs);
                }
                seen[idx] = true;
                ++real_rows;
            }
            for (int k = 1; k <= 2; ++k) {
                for (int flags = 0; flags <= 1; ++flags) {
                    const std::string name = std::string("mm:") + row.bufs + ":" +
                                             std::to_string(k) + ":" + std::to_string(flags);
                    const int exp = (k == 1) ? row.exp_k1 : row.exp_k2;
                    ++runs;
                    if (!as_expected(run_scenario(matmul_scenario(name.c_str(), row.bufs, k, flags), 2), exp)) {
                        ++bad;
                        std::printf("FAIL: %s: expected %s%d\n", name.c_str(),
                                    exp ? "fault code " : "clean halt ", exp);
                    }
                }
            }
        }
        if (real_rows != 27) {
            ++bad;
            std::printf("FAIL: matmul matrix: %d of the 27 buffer combinations listed\n", real_rows);
        }
        std::printf("%d / %d scenario runs as expected\n", runs - bad, runs);
        return bad ? 1 : 0;
    }

    // Ad-hoc reproducers: mm:<bufs>:<k>:<flags> and loadt:<cols_log2>:<xfer_len>.
    if (std::strncmp(want, "mm:", 3) == 0) {
        char bufs[4] = {};
        int k = 0, flags = 0;
        if (std::sscanf(want, "mm:%3[AWC3]:%d:%d", bufs, &k, &flags) != 3 || std::strlen(bufs) != 3 ||
            k < 1 || k > 1024 || flags < 0 || flags > 1) {
            std::fprintf(stderr, "bad MATMUL reproducer '%s' (mm:<bufs>:<k>:<flags>)\n", want);
            return 2;
        }
        return run_scenario(matmul_scenario(want, bufs, k, flags), latency).finished ? 0 : 3;
    }
    if (std::strncmp(want, "loadt:", 6) == 0) {
        int cols_log2 = 0, xfer_len = 0;
        if (std::sscanf(want, "loadt:%d:%d", &cols_log2, &xfer_len) != 2 || cols_log2 < 0 ||
            cols_log2 > 15 || xfer_len < 0 || xfer_len > 0xFFFF) {
            std::fprintf(stderr, "bad LOAD reproducer '%s' (loadt:<cols_log2>:<xfer_len>)\n", want);
            return 2;
        }
        return run_scenario(loadt_scenario(want, cols_log2, xfer_len), latency).finished ? 0 : 3;
    }

    for (auto& sc : scenarios(variant)) {
        if (std::strcmp(sc.name, want) != 0) continue;
        return run_scenario(sc, latency).finished ? 0 : 3;
    }
    std::fprintf(stderr, "unknown scenario '%s'\n", want);
    return 2;
}
