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
// usage: Vtaccel_top all                       every rule-abiding scenario at AXI
//                                              latency 1..4; exit 1 on a mismatch
//        Vtaccel_top <scenario> [latency [variant]] [+plusargs]
//                                              one scenario; prints its end state
// Two programs (wbuf_double, loadt_short) are not part of `all`: the RTL
// mis-executes them and an assertion stops the run (see the comments at their
// definitions). To check that a binary has assertions switched on, run any
// scenario with +sva_selftest: a_selftest_canary must stop it.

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

    // ---- programs that are NOT clean on the unmodified RTL (not in `all`) ----
    // Same data and MATMUL as wbuf_ref, but src1 is the WBUF copy of the
    // first operand: src1 (shared Port B) and src2 (Port W) both use WBUF.
    s.push_back({"wbuf_double", cat({ addr(0, 0x10000), addr(1, 0xB0000),
        { CONFIG_TILE(1, 1, 2),
          LOAD(ABUF, 0, 64, 0, 0), SYNC(1), LOAD(WBUF, 0, 64, 0, 0), SYNC(1),
          LOAD(WBUF, 64, 64, 0, 64), SYNC(1),
          MATMUL(WBUF, 0, WBUF, 64, ACCUM, 0, 0), SYNC(2),
          STORE(ACCUM, 0, 64, 1, 0), SYNC(1), HALT() }}), Stall{}, 8, 50000});
    // Transposed LOAD whose length is shorter than one stripe (xfer_len < C).
    s.push_back({"loadt_short", cat({ addr(0, 0x10000),
        { LOAD_T(ABUF, 0, 8, 0, 0x100, 0), SYNC(1), HALT() }}), Stall{}, 8, 200000});
    return s;
}

// Expected end state on the unmodified RTL: 0 = halts cleanly, N > 0 = faults
// with fault_code N, -1 = not part of `all` (the RTL mis-executes the program
// and an assertion stops the run).
int expected(const char* name) {
    static const struct { const char* name; int exp; } table[] = {
        {"fault_post", 1},
        {"dma_dram_oob", 2}, {"store_dram_oob", 2},
        {"dma_sram_oob", 3}, {"sys_oob", 3}, {"sys_dst_oob", 3}, {"collide", 3},
        {"wbuf_double", -1}, {"loadt_short", -1},
    };
    for (const auto& e : table)
        if (std::strcmp(e.name, name) == 0) return e.exp;
    return 0;
}

struct Result {
    bool done, fault, finished;
    int code, cycles;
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
    const Result r{bool(d->done), bool(d->fault), bool(d->done || d->fault),
                   int(d->fault_code), cycles};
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
        // Every rule-abiding scenario at four AXI latencies (and the timing
        // variants of sys_dst_oob); any assertion stops the process.
        int runs = 0, bad = 0;
        for (int v = 0; v < 8; ++v) {
            for (int lat = 1; lat <= 4; ++lat) {
                for (auto& sc : scenarios(v)) {
                    const int exp = expected(sc.name);
                    if (exp < 0) continue;
                    if (v > 0 && std::strcmp(sc.name, "sys_dst_oob") != 0) continue;
                    ++runs;
                    if (!as_expected(run_scenario(sc, lat), exp)) {
                        ++bad;
                        std::printf("FAIL: %s latency=%d variant=%d: expected %s%d\n", sc.name, lat, v,
                                    exp ? "fault code " : "clean halt ", exp);
                    }
                }
            }
        }
        std::printf("%d / %d scenario runs as expected\n", runs - bad, runs);
        return bad ? 1 : 0;
    }

    for (auto& sc : scenarios(variant)) {
        if (std::strcmp(sc.name, want) != 0) continue;
        return run_scenario(sc, latency).finished ? 0 : 3;
    }
    std::fprintf(stderr, "unknown scenario '%s'\n", want);
    return 2;
}
