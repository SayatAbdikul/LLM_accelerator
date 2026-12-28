// Verilator DMA tests for TACCEL Phase 2.
//
// Tests:
//   load_single_beat   — LOAD 1×16 bytes; verify via STORE roundtrip
//   load_multi_beat    — LOAD 16×16 bytes (256 B); verify via STORE roundtrip
//   store_roundtrip    — LOAD src→SRAM, STORE SRAM→dst; src==dst bytes
//   load_to_wbuf       — LOAD to WBUF buffer
//   load_to_accum      — LOAD to ACCUM buffer
//   addr_reg_r1        — R1 used for LOAD, R0 untouched
//   dram_oob_fault     — STORE with end_addr > DRAM_SIZE → fault_code=2
//   load_dispatch_async — LOAD dispatched (non-blocking) → SYNC(001) waits → HALT

#include "Vtaccel_top.h"
#include "Vtaccel_top___024root.h"
#include "verilated.h"
#include "include/testbench.h"

#include <array>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "test_runner.h"

using tbutil::SimHarness;
using tbutil::sram_write_row;
using tbutil::sram_read_row;
using tbutil::make_pattern;
constexpr int BUF_ABUF_ID  = tbutil::BUF_ABUF_ID;
constexpr int BUF_WBUF_ID  = tbutil::BUF_WBUF_ID;
constexpr int BUF_ACCUM_ID = tbutil::BUF_ACCUM_ID;

static void expect_dram_bytes(AXI4SlaveModel& dram, uint64_t addr,
                              const std::vector<uint8_t>& expected,
                              const char* name) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (dram.read_byte(addr + i) != expected[i])
            TEST_FAIL(name, "DRAM data mismatch");
    }
}

static void expect_dram_bytes_16(AXI4SlaveModel& dram, uint64_t addr,
                                 const uint8_t expected[16], const char* name) {
    for (int i = 0; i < 16; ++i) {
        if (dram.read_byte(addr + i) != expected[i])
            TEST_FAIL(name, "DRAM data mismatch");
    }
}

static void run_roundtrip_case(const char* name, int buf_id, int beats,
                               uint64_t src_addr, uint64_t dst_addr,
                               uint8_t seed) {
    SimHarness s;
    const size_t nbytes = size_t(beats) * 16;
    std::vector<uint8_t> src = make_pattern(nbytes, seed);
    s.dram.write_bytes(src_addr, src.data(), src.size());

    s.load({
        insn::SET_ADDR_LO(0, src_addr), insn::SET_ADDR_HI(0, 0),
        insn::LOAD(buf_id, 0, beats, 0, 0),
        insn::SYNC(0b001),
        insn::SET_ADDR_LO(1, dst_addr), insn::SET_ADDR_HI(1, 0),
        insn::STORE(buf_id, 0, beats, 1, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run(2000000);
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");
    expect_dram_bytes(s.dram, dst_addr, src, name);
    TEST_PASS(name);
}

static void expect_dma_fault_after_injection(const char* name, int xfer_len,
                                             int beat_index, int resp,
                                             int force_last) {
    SimHarness s;
    constexpr uint64_t SRC = 0x1D0000;
    std::vector<uint8_t> src = make_pattern(size_t(xfer_len) * 16, 0x44);
    s.dram.write_bytes(SRC, src.data(), src.size());

    s.load({
        insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
        insn::LOAD(BUF_ABUF_ID, 0, xfer_len, 0, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.start();

    bool dma_ar_seen = false;
    bool injected = false;
    uint64_t dma_read_base = 0;

    for (int cycle = 0; cycle < 20000; ++cycle) {
      s.step();

      const auto& read_log = s.dram.read_addr_log();
      if (!dma_ar_seen && !read_log.empty() && read_log.back() == SRC) {
          dma_ar_seen = true;
          dma_read_base = s.dram.read_beat_count();
      }

      if (dma_ar_seen && !injected &&
          s.dram.read_beat_count() == dma_read_base + uint64_t(beat_index)) {
          s.dram.inject_next_read(resp, force_last);
          injected = true;
      }

      if (s.dut->done || s.dut->fault)
          break;
    }

    if (!injected) TEST_FAIL(name, "did not inject DMA read fault");
    if (!s.dut->fault) TEST_FAIL(name, "expected fault=1");
    if (s.dut->fault_code != 2) TEST_FAIL(name, "expected fault_code=2 (DRAM_OOB)");
    TEST_PASS(name);
}

// ============================================================================
// test: LOAD 1 beat writes expected bytes directly into ABUF SRAM row 0
// ============================================================================
static void test_load_16bytes_to_sram_direct() {
    const char* name = "load_16bytes_to_sram_direct";
    SimHarness s;

    constexpr uint64_t SRC = 0x110000;
    uint8_t src[16];
    for (int i = 0; i < 16; i++) src[i] = (uint8_t)(0x55 + i);
    s.dram.write_bytes(SRC, src, 16);

    s.load({
        insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
        insn::LOAD(0/*ABUF*/, 0, 1, 0, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run();
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");

    uint8_t got[16] = {};
    sram_read_row(s.dut.get(), BUF_ABUF_ID, 0, got);
    if (std::memcmp(got, src, 16) != 0) TEST_FAIL(name, "ABUF row mismatch after LOAD");
    TEST_PASS(name);
}

// ============================================================================
// test: STORE 1 beat reads bytes directly from ABUF SRAM row 0 into DRAM
// ============================================================================
static void test_store_16bytes_from_sram_direct() {
    const char* name = "store_16bytes_from_sram_direct";
    SimHarness s;

    constexpr uint64_t DST = 0x210000;
    uint8_t src[16];
    for (int i = 0; i < 16; i++) src[i] = (uint8_t)(0xA5 ^ i);

    sram_write_row(s.dut.get(), BUF_ABUF_ID, 0, src);

    s.load({
        insn::SET_ADDR_LO(1, DST), insn::SET_ADDR_HI(1, 0),
        insn::STORE(0/*ABUF*/, 0, 1, 1, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run();
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");
    for (int i = 0; i < 16; i++) {
        if (s.dram.read_byte(DST + i) != src[i]) TEST_FAIL(name, "DRAM mismatch after STORE");
    }
    TEST_PASS(name);
}

// ============================================================================
// test: LOAD 1 beat → STORE roundtrip (ABUF)
// ============================================================================
static void test_load_single_beat() {
    const char* name = "load_single_beat";
    SimHarness s;

    // Write 16 known bytes at DRAM address 0x10000 (src)
    constexpr uint64_t SRC_ADDR  = 0x10000;
    constexpr uint64_t DST_ADDR  = 0x20000;
    uint8_t src_data[16];
    for (int i = 0; i < 16; i++) src_data[i] = (uint8_t)(0xA0 + i);
    s.dram.write_bytes(SRC_ADDR, src_data, 16);

    // Program:
    //   SET_ADDR_LO R0, SRC_ADDR   ; R0 = SRC
    //   LOAD ABUF[0], xfer=1, R0, dram_off=0
    //   SYNC 001
    //   SET_ADDR_LO R1, DST_ADDR   ; R1 = DST
    //   STORE ABUF[0], xfer=1, R1, dram_off=0
    //   SYNC 001
    //   HALT
    s.load({
        insn::SET_ADDR_LO(0, SRC_ADDR),
        insn::SET_ADDR_HI(0, 0),
        insn::LOAD (0/*ABUF*/, 0, 1, 0, 0),
        insn::SYNC (0b001),
        insn::SET_ADDR_LO(1, DST_ADDR),
        insn::SET_ADDR_HI(1, 0),
        insn::STORE(0/*ABUF*/, 0, 1, 1, 0),
        insn::SYNC (0b001),
        insn::HALT(),
    });

    s.run();
    if (!s.dut->done) TEST_FAIL(name, "DUT did not halt");
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");

    // Verify DRAM[DST] == src_data
    for (int i = 0; i < 16; i++) {
        uint8_t got = s.dram.read_byte(DST_ADDR + i);
        if (got != src_data[i]) TEST_FAIL(name, "data mismatch");
    }
    TEST_PASS(name);
}

// ============================================================================
// test: LOAD 16 beats (256 bytes) → STORE roundtrip
// ============================================================================
static void test_load_multi_beat() {
    const char* name = "load_multi_beat";
    SimHarness s;

    constexpr uint64_t SRC = 0x30000;
    constexpr uint64_t DST = 0x40000;
    constexpr int NBYTES = 256;   // 16 rows × 16 bytes

    uint8_t src[NBYTES];
    for (int i = 0; i < NBYTES; i++) src[i] = (uint8_t)i;
    s.dram.write_bytes(SRC, src, NBYTES);

    s.load({
        insn::SET_ADDR_LO(0, SRC),
        insn::SET_ADDR_HI(0, 0),
        insn::LOAD (0, 0, 16, 0, 0),   // xfer_len=16 → 256 bytes
        insn::SYNC (0b001),
        insn::SET_ADDR_LO(1, DST),
        insn::SET_ADDR_HI(1, 0),
        insn::STORE(0, 0, 16, 1, 0),
        insn::SYNC (0b001),
        insn::HALT(),
    });

    s.run();
    if (!s.dut->done) TEST_FAIL(name, "DUT did not halt");
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");

    for (int i = 0; i < NBYTES; i++) {
        if (s.dram.read_byte(DST + i) != src[i]) TEST_FAIL(name, "data mismatch");
    }
    TEST_PASS(name);
}

// ============================================================================
// test: LOAD to WBUF
// ============================================================================
static void test_load_to_wbuf() {
    const char* name = "load_to_wbuf";
    SimHarness s;

    constexpr uint64_t SRC = 0x50000;
    constexpr uint64_t DST = 0x60000;
    uint8_t src[16];
    for (int i = 0; i < 16; i++) src[i] = (uint8_t)(0xB0 + i);
    s.dram.write_bytes(SRC, src, 16);

    s.load({
        insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
        insn::LOAD (1/*WBUF*/, 0, 1, 0, 0),
        insn::SYNC (0b001),
        insn::SET_ADDR_LO(1, DST), insn::SET_ADDR_HI(1, 0),
        insn::STORE(1/*WBUF*/, 0, 1, 1, 0),
        insn::SYNC (0b001),
        insn::HALT(),
    });

    s.run();
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");
    for (int i = 0; i < 16; i++) {
        if (s.dram.read_byte(DST + i) != src[i]) TEST_FAIL(name, "data mismatch");
    }
    TEST_PASS(name);
}

// ============================================================================
// test: LOAD to ACCUM
// ============================================================================
static void test_load_to_accum() {
    const char* name = "load_to_accum";
    SimHarness s;

    constexpr uint64_t SRC = 0x70000;
    constexpr uint64_t DST = 0x80000;
    uint8_t src[16];
    for (int i = 0; i < 16; i++) src[i] = (uint8_t)(0xC0 + i);
    s.dram.write_bytes(SRC, src, 16);

    s.load({
        insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
        insn::LOAD (2/*ACCUM*/, 0, 1, 0, 0),
        insn::SYNC (0b001),
        insn::SET_ADDR_LO(1, DST), insn::SET_ADDR_HI(1, 0),
        insn::STORE(2/*ACCUM*/, 0, 1, 1, 0),
        insn::SYNC (0b001),
        insn::HALT(),
    });

    s.run();
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");
    for (int i = 0; i < 16; i++) {
        if (s.dram.read_byte(DST + i) != src[i]) TEST_FAIL(name, "data mismatch");
    }
    TEST_PASS(name);
}

// ============================================================================
// test: R1 used independently from R0
// ============================================================================
static void test_addr_reg_independence() {
    const char* name = "addr_reg_independence";
    SimHarness s;

    // Data at two separate DRAM regions
    constexpr uint64_t SRC_A = 0x90000;
    constexpr uint64_t DST_A = 0xA0000;
    constexpr uint64_t SRC_B = 0xB0000;
    constexpr uint64_t DST_B = 0xC0000;

    uint8_t pa[16], pb[16];
    for (int i = 0; i < 16; i++) { pa[i] = (uint8_t)(0x11 + i); pb[i] = (uint8_t)(0x88 + i); }
    s.dram.write_bytes(SRC_A, pa, 16);
    s.dram.write_bytes(SRC_B, pb, 16);

    // Use R2 for A (src), R3 for B (src), R0 for A (dst), R1 for B (dst)
    s.load({
        insn::SET_ADDR_LO(2, SRC_A), insn::SET_ADDR_HI(2, 0),
        insn::SET_ADDR_LO(3, SRC_B), insn::SET_ADDR_HI(3, 0),
        insn::LOAD(0/*ABUF*/, 0, 1, 2, 0),   // load A to ABUF[0]
        insn::SYNC(0b001),
        insn::LOAD(1/*WBUF*/, 0, 1, 3, 0),   // load B to WBUF[0]
        insn::SYNC(0b001),
        insn::SET_ADDR_LO(0, DST_A), insn::SET_ADDR_HI(0, 0),
        insn::SET_ADDR_LO(1, DST_B), insn::SET_ADDR_HI(1, 0),
        insn::STORE(0/*ABUF*/, 0, 1, 0, 0),
        insn::SYNC(0b001),
        insn::STORE(1/*WBUF*/, 0, 1, 1, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run();
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");
    for (int i = 0; i < 16; i++) {
        if (s.dram.read_byte(DST_A + i) != pa[i]) TEST_FAIL(name, "A data mismatch");
        if (s.dram.read_byte(DST_B + i) != pb[i]) TEST_FAIL(name, "B data mismatch");
    }
    TEST_PASS(name);
}

// ============================================================================
// test: DRAM OOB → FAULT_DRAM_OOB (code 2)
// ============================================================================
static void test_dram_oob_fault() {
    const char* name = "dram_oob_fault";
    SimHarness s;

    // Set R0 to near end of 16 MB DRAM; xfer_len=2 → 32 bytes past end
    // DRAM_SIZE = 16 MB = 0x1000000
    // addr = 0xFFFFF0 = 16777200; end = 16777200 + 32 = 0x1000010 > 0x1000000
    constexpr uint64_t NEAR_END = 0xFFFFF0;

    s.load({
        insn::SET_ADDR_LO(0, NEAR_END),
        insn::SET_ADDR_HI(0, 0),
        insn::LOAD(0, 0, 2, 0, 0),   // OOB: 2 × 16 bytes past NEAR_END
        insn::SYNC(0b001),            // will see dma_fault in SYNC_WAIT
        insn::HALT(),                 // unreachable
    });

    s.run(200000);
    if (!s.dut->fault)      TEST_FAIL(name, "expected fault=1");
    if (s.dut->fault_code != 2) TEST_FAIL(name, "expected fault_code=2 (DRAM_OOB)");
    TEST_PASS(name);
}

// ============================================================================
// test: STORE OOB -> FAULT_DRAM_OOB (code 2)
// ============================================================================
static void test_store_oob_fault() {
    const char* name = "store_oob_fault";
    SimHarness s;

    constexpr uint64_t NEAR_END = 0xFFFFF0;

    s.load({
        insn::SET_ADDR_LO(0, NEAR_END),
        insn::SET_ADDR_HI(0, 0),
        insn::STORE(0, 0, 2, 0, 0),  // OOB: 2 x 16B from 0xFFFFF0 crosses 16MB
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run(200000);
    if (!s.dut->fault) TEST_FAIL(name, "expected fault=1");
    if (s.dut->fault_code != 2) TEST_FAIL(name, "expected fault_code=2 (DRAM_OOB)");
    TEST_PASS(name);
}

// ============================================================================
// test: LOAD dispatch is non-blocking; SYNC(001) waits correctly
// ============================================================================
static void test_load_dispatch_async() {
    const char* name = "load_dispatch_async";
    SimHarness s;

    constexpr uint64_t SRC = 0xD0000;
    uint8_t src[16] = {};
    s.dram.write_bytes(SRC, src, 16);

    // LOAD dispatched → NOP → SYNC(001) → HALT
    // SYNC should stall until DMA completes, then HALT.
    s.load({
        insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
        insn::LOAD(0, 0, 1, 0, 0),
        insn::NOP(),                  // prove pipeline continues after dispatch
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run();
    if (!s.dut->done) TEST_FAIL(name, "DUT did not halt");
    if (s.dut->fault) TEST_FAIL(name, "unexpected fault");
    TEST_PASS(name);
}

// ============================================================================
// test: dram_off field shifts address correctly
// ============================================================================
static void test_dram_offset() {
    const char* name = "dram_offset";
    SimHarness s;

    // R0 = 0x50000 (base); dram_off=4 → effective = 0x50000 + 4*16 = 0x50040
    constexpr uint64_t BASE = 0x50040;   // effective address
    constexpr uint64_t DST  = 0xE0000;
    uint8_t src[16];
    for (int i = 0; i < 16; i++) src[i] = (uint8_t)(0xD0 + i);
    s.dram.write_bytes(BASE, src, 16);   // write at effective address

    s.load({
        // base address is 0x50000; dram_off=4 → 0x50000 + 64 = 0x50040
        insn::SET_ADDR_LO(0, 0x50000), insn::SET_ADDR_HI(0, 0),
        insn::LOAD(0, 0, 1, 0, 4),   // dram_off=4 → byte +64
        insn::SYNC(0b001),
        insn::SET_ADDR_LO(1, DST), insn::SET_ADDR_HI(1, 0),
        insn::STORE(0, 0, 1, 1, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run();
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");
    for (int i = 0; i < 16; i++) {
        if (s.dram.read_byte(DST + i) != src[i]) TEST_FAIL(name, "data mismatch");
    }
    TEST_PASS(name);
}

// ============================================================================
// test: xfer_len=0 LOAD leaves SRAM untouched and completes without DMA busy
// ============================================================================
static void test_zero_length_load_noop() {
    const char* name = "zero_length_load_noop";
    SimHarness s;

    constexpr uint64_t SRC = 0x102000;
    constexpr uint64_t DST = 0x104000;
    uint8_t sentinel[16];
    for (int i = 0; i < 16; ++i) sentinel[i] = uint8_t(0xE0 + i);
    sram_write_row(s.dut.get(), BUF_ABUF_ID, 0, sentinel);

    s.load({
        insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
        insn::LOAD(BUF_ABUF_ID, 0, 0, 0, 0),
        insn::SET_ADDR_LO(1, DST), insn::SET_ADDR_HI(1, 0),
        insn::STORE(BUF_ABUF_ID, 0, 1, 1, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run(20000);
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");
    expect_dram_bytes_16(s.dram, DST, sentinel, name);
    TEST_PASS(name);
}

// ============================================================================
// test: xfer_len=0 STORE leaves DRAM untouched and completes without fault
// ============================================================================
static void test_zero_length_store_noop() {
    const char* name = "zero_length_store_noop";
    SimHarness s;

    constexpr uint64_t DST = 0x106000;
    std::vector<uint8_t> sentinel = make_pattern(16, 0xA3);
    s.dram.write_bytes(DST, sentinel.data(), sentinel.size());

    s.load({
        insn::SET_ADDR_LO(0, DST), insn::SET_ADDR_HI(0, 0),
        insn::STORE(BUF_ABUF_ID, 0, 0, 0, 0),
        insn::HALT(),
    });

    s.run(5000);
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");
    expect_dram_bytes(s.dram, DST, sentinel, name);
    TEST_PASS(name);
}

// ============================================================================
// test: boundary and compiler-scale DMA transfers roundtrip correctly
// ============================================================================
static void test_large_roundtrip_lengths() {
    run_roundtrip_case("roundtrip_257_beats",  BUF_ABUF_ID, 257,  0x200000, 0x220000, 0x11);
    run_roundtrip_case("roundtrip_511_beats",  BUF_ABUF_ID, 511,  0x240000, 0x260000, 0x21);
    run_roundtrip_case("roundtrip_512_beats",  BUF_ABUF_ID, 512,  0x280000, 0x2A0000, 0x31);
    run_roundtrip_case("roundtrip_2304_beats", BUF_WBUF_ID, 2304, 0x2C0000, 0x300000, 0x41);
    run_roundtrip_case("roundtrip_2352_beats", BUF_WBUF_ID, 2352, 0x340000, 0x380000, 0x51);
    run_roundtrip_case("roundtrip_9216_beats", BUF_WBUF_ID, 9216, 0x3C0000, 0x500000, 0x61);
}

// ============================================================================
// test: fetch can interleave between DMA read bursts
// ============================================================================
static void test_fetch_interleave_between_dma_bursts() {
    const char* name = "fetch_interleave_between_dma_bursts";
    SimHarness s;

    constexpr uint64_t SRC = 0x540000;
    std::vector<uint8_t> src = make_pattern(size_t(257) * 16, 0x77);
    s.dram.write_bytes(SRC, src.data(), src.size());

    s.load({
        insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
        insn::LOAD(BUF_WBUF_ID, 0, 257, 0, 0),
        insn::NOP(),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run(200000);
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");

    const auto& read_log = s.dram.read_addr_log();
    bool interleaved = false;
    for (size_t i = 0; i + 2 < read_log.size(); ++i) {
        if (read_log[i] == SRC &&
            read_log[i + 1] < 0x1000 &&
            read_log[i + 2] == (SRC + 256 * 16)) {
            interleaved = true;
            break;
        }
    }

    if (!interleaved) TEST_FAIL(name, "expected fetch AR between DMA bursts");
    TEST_PASS(name);
}

// ============================================================================
// test: DMA read faults are surfaced for first/middle/final beats and bad RLAST
// ============================================================================
static void test_dma_read_faults() {
    expect_dma_fault_after_injection("load_rresp_fault_first_beat", 4, 0, 2, -1);
    expect_dma_fault_after_injection("load_rresp_fault_middle_beat", 4, 1, 2, -1);
    expect_dma_fault_after_injection("load_rresp_fault_final_beat", 4, 3, 2, -1);
    expect_dma_fault_after_injection("load_early_rlast_fault", 4, 1, 0, 1);
    expect_dma_fault_after_injection("load_missing_final_rlast_fault", 1, 0, 0, 0);
}

// ============================================================================
// test: non-OKAY BRESP faults STORE
// ============================================================================
static void test_store_bresp_fault() {
    const char* name = "store_bresp_fault";
    SimHarness s;

    constexpr uint64_t SRC = 0x580000;
    constexpr uint64_t DST = 0x5A0000;
    std::vector<uint8_t> src = make_pattern(16, 0x99);
    s.dram.write_bytes(SRC, src.data(), src.size());
    s.dram.inject_next_bresp(2);

    s.load({
        insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
        insn::LOAD(BUF_ABUF_ID, 0, 1, 0, 0),
        insn::SYNC(0b001),
        insn::SET_ADDR_LO(1, DST), insn::SET_ADDR_HI(1, 0),
        insn::STORE(BUF_ABUF_ID, 0, 1, 1, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run(20000);
    if (!s.dut->fault) TEST_FAIL(name, "expected fault=1");
    if (s.dut->fault_code != 2) TEST_FAIL(name, "expected fault_code=2 (DRAM_OOB)");
    TEST_PASS(name);
}

// ============================================================================
// test: Lever D transposed LOAD — LOAD_T (R,C)→(C,R) into WBUF, STORE back,
// compare against the CPU transpose. Covers cols_log2=0 (C=16) and =2 (C=64).
// ============================================================================
static void run_transpose_case(const char* name, int rows, int cols_log2) {
    SimHarness s;
    const int C = 16 << cols_log2;
    const int R = rows;
    const int nbytes = R * C;
    const int beats = nbytes / 16;
    constexpr uint64_t SRC = 0x40000;
    constexpr uint64_t DST = 0x90000;

    std::vector<uint8_t> src(nbytes);
    for (int i = 0; i < nbytes; i++) src[i] = (uint8_t)((i * 7 + 3) & 0xFF);
    s.dram.write_bytes(SRC, src.data(), src.size());

    // reference: transposed[c*R + r] = src[r*C + c]
    std::vector<uint8_t> ref(nbytes);
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++)
            ref[c * R + r] = src[r * C + c];

    s.load({
        insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
        insn::LOAD_T(1/*WBUF*/, 0, beats, 0, 0, cols_log2),
        insn::SYNC(0b001),
        insn::SET_ADDR_LO(1, DST), insn::SET_ADDR_HI(1, 0),
        insn::STORE(1/*WBUF*/, 0, beats, 1, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });

    s.run(2000000);
    if (!s.dut->done || s.dut->fault) TEST_FAIL(name, "did not halt cleanly");
    for (int i = 0; i < nbytes; i++) {
        if (s.dram.read_byte(DST + i) != ref[i]) TEST_FAIL(name, "transpose mismatch");
    }
    TEST_PASS(name);
}

static void test_transpose_load_c16() { run_transpose_case("transpose_load_c16_r32", 32, 0); }
static void test_transpose_load_c64() { run_transpose_case("transpose_load_c64_r32", 32, 2); }
static void test_transpose_load_c32() { run_transpose_case("transpose_load_c32_r16", 16, 1); }

// A strict, edge-sampled AXI slave for protocol regression. Unlike the legacy
// convenience model, this rejects illegal page-crossing bursts, varies all
// five channel delays, and checks that stalled master payloads remain stable.
// It is deliberately local: changing the timing of every historical fixture
// would obscure whether the DMA fix or the test harness changed a result.
class ProtocolMemory {
public:
    Vtaccel_top dut;
    tbcov::ModelScope cov_scope;  // after dut: flushes coverage before it dies
    std::vector<uint8_t> bytes;
    std::vector<std::pair<uint64_t, unsigned>> reads, writes;
    bool hold_instruction_reads_during_store = false;
    uint64_t instruction_read_wait_for_wvalid_from = ~uint64_t(0);
    unsigned minimum_w_stalls = 1;
    bool randomize_w_ready = true;
    unsigned stalled_w_same_buffer_s_reads = 0;
    uint64_t cycles = 0;
    std::vector<uint64_t> aw_cycles, w_cycles;
    uint64_t error_read_addr = ~uint64_t(0);
    int error_read_resp = 2;
    int error_read_last = -1;
    int error_bresp = 0;
    unsigned ar_stalls = 0, aw_stalls = 0, w_stalls = 0, r_gaps = 0, b_gaps = 0;

    explicit ProtocolMemory(uint32_t seed = 1) : bytes(16 * 1024 * 1024), rng(seed) {
        do_reset(&dut);
    }

    void program(const std::vector<uint64_t>& words) {
        for (size_t i = 0; i < words.size(); ++i)
            for (int j = 0; j < 8; ++j)
                bytes[i * 8 + j] = uint8_t(words[i] >> (56 - j * 8));
    }

    void tick() {
        dut.clk = 0;
        dut.eval();
        if (dut.m_axi_w_valid) write_valid_seen = true;
        if (read_active && !r_hold) {
            if (r_gaps != 0 && (random() & 3) != 0) {
                r_hold = true;
                const uint64_t addr = read_addr + read_index * 16;
                r_resp = addr == error_read_addr ? error_read_resp : 0;
                r_last = read_index + 1 == read_beats;
                if (addr == error_read_addr && error_read_last >= 0)
                    r_last = error_read_last;
                for (unsigned i = 0; i < 4; ++i) {
                    r_data[i] = 0;
                    for (unsigned j = 0; j < 4; ++j)
                        r_data[i] |= uint32_t(bytes.at(addr + i * 4 + j)) << (8 * j);
                }
            } else ++r_gaps;
        }
        if (b_pending && !b_hold) {
            if (b_gaps != 0 && (random() & 3) != 0) b_hold = true;
            else ++b_gaps;
        }
        // Directed first stalls make coverage independent of instruction
        // cache timing; random delays then explore additional alignments.
        dut.m_axi_ar_ready = ar_stalls != 0 && !read_active && !r_hold &&
                             ((random() & 3) != 0);
        if (hold_instruction_reads_during_store && dut.m_axi_ar_addr < 0x1000 &&
            (write_active || b_pending || b_hold || dut.m_axi_aw_valid))
            dut.m_axi_ar_ready = 0;
        if (!write_valid_seen && dut.m_axi_ar_addr < 0x1000 &&
            dut.m_axi_ar_addr >= instruction_read_wait_for_wvalid_from)
            dut.m_axi_ar_ready = 0;
        // Force at least one AW stall even for the one-burst shapes, then
        // randomize its remaining delay.
        dut.m_axi_aw_ready = aw_wait && !write_active && !b_pending && ((random() & 3) != 0);
        dut.m_axi_w_ready = w_stalls >= minimum_w_stalls && write_active &&
                            (!randomize_w_ready || (random() & 3) != 0);
        dut.m_axi_r_valid = r_hold;
        dut.m_axi_r_resp = r_resp;
        dut.m_axi_r_last = r_last;
        for (unsigned i = 0; i < 4; ++i) dut.m_axi_r_data[i] = r_data[i];
        dut.m_axi_b_valid = b_hold;
        dut.m_axi_b_resp = error_bresp;
        dut.eval();

        // A Port-S access to ABUF, at another row, while a STORE beat that was
        // read from ABUF is stalled on W and the DMA itself is off the port.
        // The two enables are not public signals (Verilator 5.055 drops the
        // wires), so taccel_top's per-engine ABUF access counters stand in for
        // them: each counts its engine's enable with the buffer equal to ABUF,
        // and is compared across the clock edge at the end of this tick. The
        // systolic only ever writes its destination, so with dst != ABUF (the
        // one test that reads this count) such an access is a src2 read.
        const auto* root = dut.rootp;
        const bool s_read_candidate =
            dut.m_axi_w_valid && !dut.m_axi_w_ready &&
            root->taccel_top__DOT__sys_sram_a_buf == BUF_ABUF_ID &&
            root->taccel_top__DOT__sram_a_buf == BUF_ABUF_ID &&
            root->taccel_top__DOT__sys_sram_a_row != root->taccel_top__DOT__sram_a_row;
        const uint64_t sys_abuf_before = root->taccel_top__DOT__obs_sys_a_abuf_cycles_q;
        const uint64_t dma_abuf_before = root->taccel_top__DOT__obs_dma_a_abuf_cycles_q;

        if (ar_wait && (!dut.m_axi_ar_valid || dut.m_axi_ar_addr != stalled_ar ||
                        dut.m_axi_ar_len != stalled_ar_len))
            TEST_FAIL("axi_protocol", "AR changed while backpressured");
        if (aw_wait && (!dut.m_axi_aw_valid || dut.m_axi_aw_addr != stalled_aw ||
                        dut.m_axi_aw_len != stalled_aw_len))
            TEST_FAIL("axi_protocol", "AW changed while backpressured");
        if (w_wait) {
            if (!dut.m_axi_w_valid || dut.m_axi_w_last != stalled_wlast ||
                dut.m_axi_w_strb != stalled_strb)
                TEST_FAIL("axi_protocol", "W control changed while backpressured");
            for (int i = 0; i < 4; ++i)
                if (dut.m_axi_w_data[i] != stalled_wdata[i]) {
                    std::fprintf(stderr, "Concurrent same-buffer different-row Port-S reads: %u\n",
                                 stalled_w_same_buffer_s_reads);
                    TEST_FAIL("axi_protocol", "W data changed while backpressured");
                }
        }
        ar_wait = dut.m_axi_ar_valid && !dut.m_axi_ar_ready;
        aw_wait = dut.m_axi_aw_valid && !dut.m_axi_aw_ready;
        w_wait = dut.m_axi_w_valid && !dut.m_axi_w_ready;
        if (ar_wait) {
            ++ar_stalls; stalled_ar = dut.m_axi_ar_addr; stalled_ar_len = dut.m_axi_ar_len;
        }
        if (aw_wait) {
            ++aw_stalls; stalled_aw = dut.m_axi_aw_addr; stalled_aw_len = dut.m_axi_aw_len;
        }
        if (w_wait) {
            ++w_stalls; stalled_wlast = dut.m_axi_w_last; stalled_strb = dut.m_axi_w_strb;
            for (int i = 0; i < 4; ++i) stalled_wdata[i] = dut.m_axi_w_data[i];
        }
        if (dut.m_axi_r_valid && dut.m_axi_r_ready) {
            r_hold = false;
            if (++read_index == read_beats) read_active = false;
        }
        if (dut.m_axi_b_valid && dut.m_axi_b_ready) b_pending = b_hold = false;
        if (dut.m_axi_ar_valid && dut.m_axi_ar_ready) {
            check_burst(dut.m_axi_ar_addr, dut.m_axi_ar_len,
                        dut.m_axi_ar_size, dut.m_axi_ar_burst);
            read_addr = dut.m_axi_ar_addr;
            read_beats = unsigned(dut.m_axi_ar_len) + 1;
            read_index = 0;
            read_active = true;
            reads.emplace_back(read_addr, read_beats);
        }
        if (dut.m_axi_aw_valid && dut.m_axi_aw_ready) {
            check_burst(dut.m_axi_aw_addr, dut.m_axi_aw_len,
                        dut.m_axi_aw_size, dut.m_axi_aw_burst);
            write_addr = dut.m_axi_aw_addr;
            write_beats = unsigned(dut.m_axi_aw_len) + 1;
            write_index = 0;
            write_active = true;
            writes.emplace_back(write_addr, write_beats);
            aw_cycles.push_back(cycles);
        }
        if (dut.m_axi_w_valid && dut.m_axi_w_ready) {
            w_cycles.push_back(cycles);
            if (!write_active || bool(dut.m_axi_w_last) != (write_index + 1 == write_beats))
                TEST_FAIL("axi_protocol", "unexpected W beat or WLAST");
            const uint64_t addr = write_addr + write_index * 16;
            for (unsigned i = 0; i < 16; ++i)
                if ((dut.m_axi_w_strb >> i) & 1)
                    bytes.at(addr + i) = uint8_t(dut.m_axi_w_data[i / 4] >> (8 * (i % 4)));
            if (++write_index == write_beats) {
                write_active = false;
                b_pending = true;
            }
        }
        dut.clk = 1;
        dut.eval();
        if (s_read_candidate &&
            root->taccel_top__DOT__obs_sys_a_abuf_cycles_q == sys_abuf_before + 1 &&
            root->taccel_top__DOT__obs_dma_a_abuf_cycles_q == dma_abuf_before)
            ++stalled_w_same_buffer_s_reads;
        ++cycles;
    }

    void run() {
        dut.start = 1;
        tick();
        dut.start = 0;
        for (int i = 0; i < 300000; ++i) {
            tick();
            if (dut.done || dut.fault) return;
        }
        TEST_FAIL("axi_protocol", "simulation timeout");
    }

private:
    uint32_t rng;
    bool write_valid_seen = false;
    bool read_active = false, write_active = false, r_hold = false;
    bool b_pending = false, b_hold = false, r_last = false;
    unsigned read_beats = 0, read_index = 0, write_beats = 0, write_index = 0;
    uint64_t read_addr = 0, write_addr = 0;
    int r_resp = 0;
    uint32_t r_data[4] = {};
    bool ar_wait = false, aw_wait = false, w_wait = false, stalled_wlast = false;
    uint64_t stalled_ar = 0, stalled_aw = 0;
    unsigned stalled_ar_len = 0, stalled_aw_len = 0, stalled_strb = 0;
    uint32_t stalled_wdata[4] = {};

    uint32_t random() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return rng;
    }
    void check_burst(uint64_t addr, unsigned len, unsigned size, unsigned burst) {
        if ((addr & 15) || size != 4 || burst != 1 ||
            (addr & 4095) + (len + 1) * 16 > 4096 || addr + (len + 1) * 16 > bytes.size())
            TEST_FAIL("axi_protocol", "unaligned, out-of-range or 4-KiB-crossing AXI burst");
    }
};

using BurstLog = std::vector<std::pair<uint64_t, unsigned>>;

static uint8_t strict_source_byte(uint64_t address) {
    // Mix the full address so adjacent transpose stripes and 4-KiB pages
    // cannot accidentally share the old fixture's 256-byte-period pattern.
    uint64_t mixed = address + 0x9e3779b97f4a7c15ULL;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
    return uint8_t(mixed ^ (mixed >> 31));
}

static BurstLog expected_burst_log(uint64_t address, unsigned nbytes,
                                  unsigned stripe_bytes) {
    BurstLog result;
    // A normal transfer has one logical stripe. Transpose loads fetch each
    // 16-row stripe separately, splitting only where an AXI page ends.
    for (unsigned stripe = 0; stripe < nbytes; stripe += stripe_bytes) {
        unsigned left = stripe_bytes;
        while (left != 0) {
            const unsigned page_left = 4096 - unsigned(address & 4095);
            const unsigned bytes = left < page_left ? left : page_left;
            result.emplace_back(address, bytes / 16);
            address += bytes;
            left -= bytes;
        }
    }
    return result;
}

static void test_page_boundaries_with_backpressure() {
    // Exercise short first bursts, more than one page, one-beat burst tails,
    // and each supported transpose width. Addresses deliberately differ
    // between LOAD and STORE so their burst decompositions differ too.
    const unsigned offsets[] = {0xff0, 0xfe0, 0x130, 0};
    for (int transpose = -1; transpose < 3; ++transpose) {
        for (unsigned off : offsets) {
            ProtocolMemory s(1 + off + 17 * (transpose + 1));
            const uint64_t src = 0x100000 + off;
            const uint64_t dst = 0x200000 + ((off + 0x10) & 0xfff);
            const unsigned columns = transpose < 0 ? 16 : (16u << transpose);
            const unsigned rows = transpose < 0 ? 513 : 80;
            const unsigned nbytes = transpose < 0 ? rows * 16 : rows * columns;
            std::vector<uint8_t> expected(nbytes);
            for (unsigned i = 0; i < nbytes; ++i)
                s.bytes[src + i] = strict_source_byte(src + i);
            for (unsigned i = 0; i < nbytes; ++i) {
                const unsigned dest = transpose < 0 ? i : (i % columns) * rows + i / columns;
                expected[dest] = s.bytes[src + i];
            }
            s.program({
                insn::SET_ADDR_LO(0, src), insn::SET_ADDR_HI(0, 0),
                transpose < 0 ? insn::LOAD(BUF_WBUF_ID, 0, nbytes / 16, 0, 0)
                              : insn::LOAD_T(BUF_WBUF_ID, 0, nbytes / 16, 0, 0, transpose),
                insn::NOP(), insn::NOP(), insn::SYNC(1),
                insn::SET_ADDR_LO(1, dst), insn::SET_ADDR_HI(1, 0),
                insn::STORE(BUF_WBUF_ID, 0, nbytes / 16, 1, 0), insn::SYNC(1), insn::HALT(),
            });
            s.run();
            if (!s.dut.done || s.dut.fault)
                TEST_FAIL("page_boundary_backpressure", "unexpected fault");
            BurstLog dma_reads;
            for (const auto& burst : s.reads)
                if (burst.first >= 0x1000) dma_reads.push_back(burst);
            if (dma_reads != expected_burst_log(src, nbytes,
                    transpose < 0 ? nbytes : 16 * columns))
                TEST_FAIL("page_boundary_backpressure", "DMA AR addresses/lengths differ from expected page/stripe sequence");
            if (s.writes != expected_burst_log(dst, nbytes, nbytes))
                TEST_FAIL("page_boundary_backpressure", "DMA AW addresses/lengths differ from expected page sequence");
            for (unsigned i = 0; i < nbytes; ++i)
                if (s.bytes[dst + i] != expected[i])
                    TEST_FAIL("page_boundary_backpressure", "roundtrip/transpose mismatch");
            if (s.ar_stalls == 0 || s.aw_stalls == 0 || s.w_stalls == 0 ||
                s.r_gaps == 0 || s.b_gaps == 0)
                TEST_FAIL("page_boundary_backpressure", "backpressure scenario not exercised");
        }
    }
    TEST_PASS("page_boundary_backpressure_16_shapes");
}

static void test_effective_address_overflow() {
    for (bool store : {false, true}) {
        ProtocolMemory s;
        s.program({
            insn::SET_ADDR_LO(0, 0x0ffffff0), insn::SET_ADDR_HI(0, 0x0fffffff),
            store ? insn::STORE(BUF_ABUF_ID, 0, 1, 0, 1)
                  : insn::LOAD(BUF_ABUF_ID, 0, 1, 0, 1),
            insn::SYNC(1), insn::HALT(),
        });
        const uint8_t sentinel[16] = {0x5a};
        sram_write_row(&s.dut, BUF_ABUF_ID, 0, sentinel);
        s.run();
        if (!s.dut.fault || s.dut.fault_code != 2 || !s.writes.empty())
            TEST_FAIL("effective_address_overflow", "missing pre-side-effect DRAM fault");
        uint8_t got[16];
        sram_read_row(&s.dut, BUF_ABUF_ID, 0, got);
        if (std::memcmp(got, sentinel, 16))
            TEST_FAIL("effective_address_overflow", "overflow LOAD modified SRAM");
    }
    TEST_PASS("effective_address_overflow_load_store");
}

static void test_split_transpose_response_errors() {
    for (int kind = 0; kind < 3; ++kind) {
        ProtocolMemory s(10 + kind);
        constexpr uint64_t SRC = 0x100ff0;
        s.program({insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
                   insn::LOAD_T(BUF_WBUF_ID, 0, 64, 0, 0, 2),
                   insn::SYNC(1), insn::HALT()});
        s.error_read_addr = kind == 0 ? SRC + 16 : SRC;
        s.error_read_resp = kind == 0 ? 2 : 0;
        s.error_read_last = kind == 0 ? -1 : (kind == 1 ? 0 : 1);
        // kind 2 injects early RLAST into the second, longer subburst.
        if (kind == 2) s.error_read_addr = SRC + 16;
        const uint8_t sentinel[16] = {0xa5};
        sram_write_row(&s.dut, BUF_WBUF_ID, 0, sentinel);
        s.run();
        if (!s.dut.fault || s.dut.fault_code != 2)
            TEST_FAIL("split_transpose_response_error", "missing DRAM fault");
        uint8_t got[16];
        sram_read_row(&s.dut, BUF_WBUF_ID, 0, got);
        if (std::memcmp(got, sentinel, 16))
            TEST_FAIL("split_transpose_response_error", "incomplete stripe was written to SRAM");
    }
    TEST_PASS("split_transpose_response_errors");
}

static void test_store_instruction_coherence() {
    ProtocolMemory s;
    s.hold_instruction_reads_during_store = true;
    constexpr uint64_t SRC = 0x100000;
    const uint64_t store = insn::STORE(BUF_ABUF_ID, 0, 1, 1, 0);
    const uint64_t patch[] = {store, insn::HALT()};
    for (unsigned i = 0; i < 16; ++i)
        s.bytes[SRC + i] = uint8_t(patch[i / 8] >> (56 - 8 * (i % 8)));
    // Fetching STORE at even PC 6 caches the old SYNC at odd PC 7. The
    // store replaces that same beat. AXI deliberately delays the next fetch
    // until the write completes; the enabled cache must also observe HALT.
    s.program({insn::SET_ADDR_LO(0, SRC), insn::SET_ADDR_HI(0, 0),
               insn::LOAD(BUF_ABUF_ID, 0, 1, 0, 0), insn::SYNC(1),
               insn::SET_ADDR_LO(1, 48), insn::SET_ADDR_HI(1, 0),
               store, insn::SYNC(1), uint64_t(0x0e) << 59});
    s.run();
    if (!s.dut.done || s.dut.fault)
        TEST_FAIL("store_instruction_coherence", "cached pre-STORE instruction was executed");
    TEST_PASS("store_instruction_coherence");
}

static void check_unstalled_store_cadence() {
    const char* name = "unstalled_store_cadence";
    ProtocolMemory s;
    constexpr uint64_t DST = 0x200ff0;
    constexpr unsigned BEATS = 7;
    s.minimum_w_stalls = 0;
    s.randomize_w_ready = false;
    for (unsigned row = 0; row < BEATS; ++row) {
        uint8_t data[16];
        for (unsigned i = 0; i < 16; ++i) data[i] = strict_source_byte(DST + row * 16 + i);
        sram_write_row(&s.dut, BUF_WBUF_ID, row, data);
    }
    s.program({insn::SET_ADDR_LO(0, DST), insn::SET_ADDR_HI(0, 0),
               insn::STORE(BUF_WBUF_ID, 0, BEATS, 0, 0), insn::SYNC(1), insn::HALT()});
    s.run();
    if (!s.dut.done || s.dut.fault || s.w_stalls || s.w_cycles.size() != BEATS ||
        s.writes != expected_burst_log(DST, BEATS * 16, BEATS * 16))
        TEST_FAIL(name, "unexpected transfer, stall or fault");
    unsigned beat = 0;
    for (unsigned burst = 0; burst < s.writes.size(); ++burst)
        for (unsigned local = 0; local < s.writes[burst].second; ++local, ++beat)
            if (s.w_cycles[beat] != s.aw_cycles[burst] + 2 + 2 * local)
                TEST_FAIL(name, "unstalled AW/PRE/W cadence changed");
    for (unsigned i = 0; i < BEATS * 16; ++i)
        if (s.bytes[DST + i] != strict_source_byte(DST + i))
            TEST_FAIL(name, "STORE payload mismatch");
    std::printf("INFO: unstalled STORE total cycles=%llu fetch_buffer=%u\n",
                static_cast<unsigned long long>(s.cycles),
                unsigned(s.dut.rootp->taccel_top__DOT__obs_fetch_buffer_enable_w));
    std::fflush(stdout);
}

static void test_stalled_store_with_systolic_same_buffer_read() {
    const char* name = "stalled_store_with_systolic_same_buffer_read";
    check_unstalled_store_cadence();
    ProtocolMemory s;
    constexpr uint64_t DST = 0x200000;
    uint8_t stored[16], ones[16], twos[16];
    for (unsigned i = 0; i < 16; ++i) {
        stored[i] = strict_source_byte(DST + i);
        ones[i] = 1;
        twos[i] = 2;
    }
    sram_write_row(&s.dut, BUF_ABUF_ID, 64, stored);
    for (unsigned row = 0; row < 16; ++row) {
        sram_write_row(&s.dut, BUF_ABUF_ID, row, ones);
        sram_write_row(&s.dut, BUF_ABUF_ID, 16 + row, twos);
    }
    // STORE is the odd instruction in its beat, so the following MATMUL
    // requires a new AR with either fetch mode. Delay that AR until the DMA
    // has completed its SRAM pre-read, then allow legal Port-S reads of
    // different rows in the same physical ABUF while WVALID is backpressured.
    s.instruction_read_wait_for_wvalid_from = 32;
    s.minimum_w_stalls = 1024;
    s.program({insn::SET_ADDR_LO(0, DST), insn::SET_ADDR_HI(0, 0),
               insn::CONFIG_TILE(1, 1, 1), insn::STORE(BUF_ABUF_ID, 64, 1, 0, 0),
               insn::MATMUL(BUF_ABUF_ID, 0, BUF_ABUF_ID, 16, BUF_ACCUM_ID, 0, 0),
               insn::SYNC(3), insn::HALT()});
    s.run();
    if (!s.dut.done || s.dut.fault) TEST_FAIL(name, "did not halt cleanly");
    if (s.stalled_w_same_buffer_s_reads == 0)
        TEST_FAIL(name, "concurrent same-buffer different-row Port-S reads were not exercised");
    for (unsigned i = 0; i < 16; ++i)
        if (s.bytes[DST + i] != stored[i]) TEST_FAIL(name, "STORE payload was corrupted");
    for (unsigned row = 0; row < 64; ++row) {
        uint8_t got[16];
        sram_read_row(&s.dut, BUF_ACCUM_ID, row, got);
        for (unsigned lane = 0; lane < 4; ++lane)
            if (got[lane * 4] != 32 || got[lane * 4 + 1] ||
                got[lane * 4 + 2] || got[lane * 4 + 3])
                TEST_FAIL(name, "concurrent MATMUL output mismatch");
    }
    TEST_PASS(name);
}

static void test_fetch_counter_ignores_busy_start() {
    const char* name = "fetch_counter_ignores_busy_start";
    ProtocolMemory s;
    std::vector<uint64_t> program(64, insn::NOP());
    program.push_back(insn::HALT());
    s.program(program);
    auto* root = s.dut.rootp;
    if (root->taccel_top__DOT__obs_fetch_read_count_q != 0)
        TEST_FAIL(name, "reset did not clear the fetch-read counter");
    s.dut.start = 1;
    s.tick();
    if (root->taccel_top__DOT__obs_fetch_read_count_q != 0)
        TEST_FAIL(name, "accepted start did not begin with an empty counter");

    unsigned reads_with_start_high = 0;
    bool repeated_start_with_prior_reads = false;
    for (unsigned cycle = 0; cycle < 2000 && !s.dut.done && !s.dut.fault; ++cycle) {
        // Keep start high after the initial acceptance, then reassert it once
        // as a held level and once as a pulse while the same program is busy.
        s.dut.start = cycle < 20 || (cycle >= 40 && cycle < 50) || cycle == 70;
        const size_t reads_before = s.reads.size();
        if (cycle == 40 && reads_before != 0)
            repeated_start_with_prior_reads = true;
        s.tick();
        if (s.dut.start && s.reads.size() != reads_before) ++reads_with_start_high;
        // This program has no DMA reads: every accepted external AR is fetch.
        if (root->taccel_top__DOT__obs_fetch_read_count_q != s.reads.size())
            TEST_FAIL(name, "held/repeated busy start discarded accepted fetch reads");
    }
    if (!s.dut.done || s.dut.fault || !repeated_start_with_prior_reads ||
        reads_with_start_high == 0)
        TEST_FAIL(name, "program or held/repeated-start coverage was incomplete");

    const uint64_t completed_reads = root->taccel_top__DOT__obs_fetch_read_count_q;
    s.dut.start = 1;
    for (unsigned cycle = 0; cycle < 3; ++cycle) s.tick();
    if (!s.dut.done || root->taccel_top__DOT__obs_fetch_read_count_q != completed_reads)
        TEST_FAIL(name, "ignored terminal start changed the completed-run count");

    // Restart is reset-qualified: neither the controller nor the other run
    // counters accept a new run directly from HALT. Keep that behavior intact.
    s.dut.start = 0;
    do_reset(&s.dut);
    if (root->taccel_top__DOT__obs_fetch_read_count_q != 0)
        TEST_FAIL(name, "second reset did not clear the counter");
    const size_t read_base = s.reads.size();
    s.program({insn::NOP(), insn::HALT()});
    s.run();
    if (!s.dut.done || s.dut.fault || s.reads.size() == read_base ||
        root->taccel_top__DOT__obs_fetch_read_count_q != s.reads.size() - read_base)
        TEST_FAIL(name, "reset-qualified new run counted prior-run reads");
    TEST_PASS(name);
}

// ============================================================================
// Port A / Port S same-buffer, same-cycle collision (sram_subsystem.s_collision)
// ============================================================================
//
// Contract under test (rtl/common/src/memory/sram_subsystem.sv "Port S";
// docs/porta_bus_split.md "The fix" items 1 and 3; README "same-buffer Port
// A/S collisions fault"):
//   * ABUF, WBUF and ACCUM each have ONE physical Port A. It is shared by
//     channel A (helper > SFU > DMA) and by the systolic's own channel S.
//   * Different buffers in the same cycle: both channels proceed.
//   * The SAME buffer in the SAME cycle: A keeps the port, the S access is
//     dropped, and `s_collision` becomes the architectural fault
//     FAULT_SRAM_OOB (taccel_top.sv sys_sram_fault_now / ext_fault_code_w).
//   * The same buffer in DIFFERENT cycles is legal (see
//     stalled_store_with_systolic_same_buffer_read above).
//
// Program (PC in brackets; the DMA instruction follows the MATMUL directly):
//   [0..3] SET_ADDR R0/R1   [4] CONFIG_TILE 1x1x1   [5] MATMUL
//   [6] LOAD|STORE (the collider)   [7] SYNC(DMA|SYS)
//   [8] LOAD WBUF[SIDE_ROW] (the "later instruction")   [9] SYNC(DMA)   [10] HALT
// (the after_sync control inserts SYNC(SYS) at [6]; everything else moves down one)
// The fault_at_halt variant ends the program right after the collider:
//   [6] LOAD|STORE   [7] HALT
// HALT is an implicit full barrier (see "HALT / done contract" below), so the
// same checks apply: the fault rises on the clock edge of the first overlap,
// `done` is never asserted, and the HALT does not retire.
//
// WHY THE OVERLAP IS GUARANTEED (it does not depend on the fetch mode or on
// the exact phase of either engine). Let T0 be the cycle in which the MATMUL
// is issued. With the chained array this Makefile builds (SYSTOLIC_ARCH_MODE=1,
// 46 lanes) systolic_controller.sv then drives channel S in two windows of
// CONSECUTIVE cycles:
//   src2 stream : ST_READ_REQ + ST_READ_USE lanes 0..14 = 16 read cycles,
//                 T0+19 .. T0+34 (after INIT_TILE, A_LOAD_REQ, 16x A_LOAD_LATCH);
//                 only when src2 is not WBUF (WBUF src2 uses the W port).
//   ACCUM drain : 64x ST_DRAIN_WR = 64 write cycles, T0+67 .. T0+130.
// The DMA instruction is issued at T0+6, with and without the fetch buffer
// (unbuffered: AR, fixed AXI latency 2, one cycle for the slave model to drop
// its previous RVALID, capture). From there dma_engine.sv runs
//   LOAD : DISPATCH_CHECK, LOAD_AR, then one SRAM write per accepted R beat.
//          The slave model returns the first beat 3 cycles after AR and then
//          one beat every 3 cycles: writes at T0+11 + 3n, n = 0..63.
//   STORE: DISPATCH_CHECK, STORE_AW, then (SRAM_PRE read, W) pairs; the model
//          never back-pressures W: reads at T0+9 + 2n, n = 0..127.
// DMA_DRAM is 4 KiB aligned and both lengths are <= 256 beats, so the transfer
// is ONE burst and that cadence is unbroken from T0+11 to T0+200 (LOAD) and
// from T0+9 to T0+263 (STORE). Every S window above starts later, ends
// earlier, and is longer than the DMA period (16 and 64 consecutive cycles
// versus one access every 3 or 2 cycles), so at least one cycle must have both
// channels enabled. Predicted first overlap: T0+20 / T0+68 (LOAD: src2 / drain)
// and T0+19 / T0+67 (STORE); the INFO lines print the measured values, which
// are exactly these in both fetch modes. The margins are large on purpose: the
// DMA instruction could be issued 20 cycles later, or the DMA could slow to
// one access per 16 cycles, and even the short src2 window would still be hit.
//
// The overlap is nevertheless OBSERVED, not assumed. Every cycle the bench reads
// taccel_top's co-access counter (raw sys_sram_a_en & dma_sram_en on one buffer,
// independent of the collision logic) together with both channels' buffer and
// row wires. A fault test FAILS if that counter never moves, if the overlap is
// not on the rows this test set up, if the fault does not rise on the clock
// edge of the first overlap, or if the DUT's own record of the denied access
// (obs_sys_porta_lost_q, derived from s_collision) disagrees.
namespace port_collision {

constexpr uint64_t DMA_DRAM  = 0x600000;  // 4 KiB aligned: one AXI burst
constexpr uint64_t SIDE_DRAM = 0x640000;
constexpr int SRC1_ROW    = 0;     // ABUF rows 0..15         : A (16x16 INT8)
constexpr int SRC2_ROW    = 16;    // src2 buffer rows 16..31 : B (16x16 INT8)
constexpr int DST_ROW     = 0;     // ACCUM rows 0..63        : A x B (16x16 INT32)
constexpr int DMA_ROW     = 512;   // DMA rows; every MATMUL row is below 64
constexpr int SIDE_ROW    = 1024;  // WBUF row written by the LOAD after the SYNC
constexpr int LOAD_BEATS  = 64;
constexpr int STORE_BEATS = 128;
constexpr int RUN_LIMIT   = 4000;  // cycles; the longest clean run takes < 600
constexpr int POST_FAULT_CYCLES = 1000;  // > the 263 cycles either engine still needs
constexpr int HALT_DECODED_MARGIN = 6;   // cycles from the HALT's fetch AR to the collision
constexpr unsigned MATMUL_PC          = 5;
constexpr unsigned OPCODE_MATMUL      = 0x0A;
constexpr unsigned FAULT_SRAM_OOB     = 3;
constexpr unsigned OBS_FAULT_SRC_SRAM = 5;

enum class Variant { Collide, CollideAtHalt, OtherBuffer, AfterSync };

struct Shape {
    const char* tag;
    bool dma_is_store;  // channel A access: SRAM read (STORE) or SRAM write (LOAD)
    bool sys_write;     // channel S access: ACCUM drain write or src2 stream read
};

using Row = std::array<uint8_t, 16>;

static Row get_row(Vtaccel_top* dut, int buf, int row) {
    Row out{};
    sram_read_row(dut, buf, row, out.data());
    return out;
}

// Background pattern for every row/beat a test expects to be overwritten (or
// expects to stay untouched). Never equal to a payload or a product row; the
// places where a check depends on that are guarded explicitly.
static Row fill_row(int buf, int row) {
    Row out{};
    for (int i = 0; i < 16; ++i)
        out[i] = uint8_t(0xA5 ^ (buf * 0x40) ^ (row * 7) ^ (i * 29));
    return out;
}

static int mat_a(int i, int k) { return ((i * 7 + k * 5 + 3) % 11) - 5; }
static int mat_b(int k, int j) { return ((k * 3 + j * 9 + 1) % 13) - 6; }

static void run_case(const Shape& shape, Variant variant) {
    char name[96];
    std::snprintf(name, sizeof name, "%s_%s",
                  variant == Variant::Collide         ? "port_collision_fault"
                  : variant == Variant::CollideAtHalt ? "port_collision_fault_at_halt"
                  : variant == Variant::OtherBuffer   ? "port_no_collision_other_buffer"
                                                      : "port_no_collision_after_sync",
                  shape.tag);
    const bool collide = variant == Variant::Collide || variant == Variant::CollideAtHalt;

    SimHarness s;
    Vtaccel_top* dut = s.dut.get();
    const auto* root = dut->rootp;

    // s_buf: the buffer the systolic addresses on channel S in this shape.
    // WBUF as src2 keeps channel S silent until the drain (W port instead).
    const int s_buf    = shape.sys_write ? BUF_ACCUM_ID : BUF_ABUF_ID;
    const int src2_buf = shape.sys_write ? BUF_WBUF_ID : BUF_ABUF_ID;
    const int dma_buf  = variant != Variant::OtherBuffer ? s_buf
                         : shape.sys_write ? BUF_ABUF_ID : BUF_WBUF_ID;
    const int beats    = shape.dma_is_store ? STORE_BEATS : LOAD_BEATS;
    const int sys_row_lo = shape.sys_write ? DST_ROW : SRC2_ROW;
    const int sys_row_hi = sys_row_lo + (shape.sys_write ? 64 : 16);

    // ---- fixture: MATMUL operands, exact INT32 product, ACCUM background ----
    Row want_c[64];
    for (int r = 0; r < 16; ++r) {
        Row a_row{}, b_row{};
        for (int k = 0; k < 16; ++k) {
            a_row[k] = uint8_t(mat_a(r, k));
            b_row[k] = uint8_t(mat_b(r, k));
        }
        sram_write_row(dut, BUF_ABUF_ID, SRC1_ROW + r, a_row.data());
        sram_write_row(dut, src2_buf, SRC2_ROW + r, b_row.data());
        for (int j = 0; j < 16; ++j) {
            int32_t acc = 0;
            for (int k = 0; k < 16; ++k) acc += mat_a(r, k) * mat_b(k, j);
            for (int byte = 0; byte < 4; ++byte)
                want_c[r * 4 + j / 4][(j % 4) * 4 + byte] = uint8_t(uint32_t(acc) >> (8 * byte));
        }
    }
    for (int row = 0; row < 64; ++row) {
        const Row fill = fill_row(BUF_ACCUM_ID, DST_ROW + row);
        if (fill == want_c[row]) TEST_FAIL(name, "fixture: ACCUM background equals the product");
        sram_write_row(dut, BUF_ACCUM_ID, DST_ROW + row, fill.data());
    }

    // ---- fixture: DMA payload. LOAD: DRAM -> SRAM; STORE: SRAM -> DRAM ----
    std::vector<Row> payload(beats);
    for (int beat = 0; beat < beats; ++beat) {
        const uint64_t addr = DMA_DRAM + uint64_t(beat) * 16;
        for (int i = 0; i < 16; ++i) payload[beat][i] = strict_source_byte(addr + i);
        const Row fill = fill_row(dma_buf, DMA_ROW + beat);
        if (fill == payload[beat]) TEST_FAIL(name, "fixture: DMA background equals the payload");
        if (shape.dma_is_store) {
            sram_write_row(dut, dma_buf, DMA_ROW + beat, payload[beat].data());
            s.dram.write_bytes(addr, fill.data(), 16);
        } else {
            s.dram.write_bytes(addr, payload[beat].data(), 16);
            sram_write_row(dut, dma_buf, DMA_ROW + beat, fill.data());
        }
    }

    // ---- fixture: the side effect of the LOAD that follows the SYNC ----
    Row side_data{};
    for (int i = 0; i < 16; ++i) side_data[i] = strict_source_byte(SIDE_DRAM + i);
    const Row side_fill = fill_row(BUF_WBUF_ID, SIDE_ROW);
    if (side_fill == side_data) TEST_FAIL(name, "fixture: side-effect background equals its data");
    s.dram.write_bytes(SIDE_DRAM, side_data.data(), 16);
    sram_write_row(dut, BUF_WBUF_ID, SIDE_ROW, side_fill.data());

    std::vector<uint64_t> prog = {
        insn::SET_ADDR_LO(0, DMA_DRAM),  insn::SET_ADDR_HI(0, 0),
        insn::SET_ADDR_LO(1, SIDE_DRAM), insn::SET_ADDR_HI(1, 0),
        insn::CONFIG_TILE(1, 1, 1),
        insn::MATMUL(BUF_ABUF_ID, SRC1_ROW, src2_buf, SRC2_ROW, BUF_ACCUM_ID, DST_ROW, 0),
    };
    if (prog.size() != MATMUL_PC + 1) TEST_FAIL(name, "fixture: MATMUL is not at MATMUL_PC");
    if (variant == Variant::AfterSync) prog.push_back(insn::SYNC(0b010));
    prog.push_back(shape.dma_is_store ? insn::STORE(dma_buf, DMA_ROW, beats, 0, 0)
                                      : insn::LOAD(dma_buf, DMA_ROW, beats, 0, 0));
    // Instructions that retire before the barrier (the SYNC, or the HALT).
    const uint64_t insns_before_sync = prog.size();
    if (variant != Variant::CollideAtHalt) {
        prog.push_back(insn::SYNC(0b011));
        prog.push_back(insn::LOAD(BUF_WBUF_ID, SIDE_ROW, 1, 1, 0));
        prog.push_back(insn::SYNC(0b001));
    }
    prog.push_back(insn::HALT());
    s.load(prog);

    // ---- per-cycle observation ----
    // Only signals the RTL marks `verilator public_flat_rd` are used, so the
    // same source builds on every Verilator version. The enables themselves are
    // not public; taccel_top counts them instead:
    //   obs_dma_sys_coaccess_{same,diff}_buf_q += sys_sram_a_en & dma_sram_en,
    //   bucketed by sys_sram_a_buf == dma_sram_buf (while the run is active).
    // Neither counter depends on s_collision, so a +1 on a clock edge is direct
    // evidence that both raw requests were up in that cycle.
    struct {
        int      cycle = 0;
        int      first = -1;           // cycle of the first same-buffer overlap
        int      sys_busy_first = -1;  // characterisation only
        uint64_t same_buf = 0, diff_buf = 0;  // counters as of the previous edge
        uint64_t axi_w_beats = 0, sys_busy_cycles = 0;
        // Both channels' request wires in the current cycle, before the edge.
        unsigned sys_buf = 0, sys_row = 0, a_buf = 0, a_row = 0;
        bool     intended = false;     // the buffer and row ranges this test set up
        Row      pre_sys_row{}, pre_dma_row{};
    } o;
    auto observe = [&] {
        if (root->taccel_top__DOT__sys_busy) {
            ++o.sys_busy_cycles;
            if (o.sys_busy_first < 0) o.sys_busy_first = o.cycle;
        }
        if (dut->m_axi_w_valid && dut->m_axi_w_ready) ++o.axi_w_beats;
        if (o.first >= 0) return;  // frozen at the first overlap
        o.sys_buf = root->taccel_top__DOT__sys_sram_a_buf;
        o.sys_row = root->taccel_top__DOT__sys_sram_a_row;
        o.a_buf   = root->taccel_top__DOT__sram_a_buf;  // helper and SFU idle: the DMA's
        o.a_row   = root->taccel_top__DOT__sram_a_row;
        o.intended = o.sys_buf == unsigned(s_buf) && o.a_buf == unsigned(s_buf) &&
                     int(o.sys_row) >= sys_row_lo && int(o.sys_row) < sys_row_hi &&
                     int(o.a_row) >= DMA_ROW && int(o.a_row) < DMA_ROW + beats;
        if (o.intended) {
            o.pre_sys_row = get_row(dut, s_buf, int(o.sys_row));
            o.pre_dma_row = get_row(dut, s_buf, int(o.a_row));
        }
    };

    auto dma_beats_done = [&] {
        int done = 0;
        for (int beat = 0; beat < beats; ++beat) {
            bool same = true;
            if (shape.dma_is_store) {
                for (int i = 0; i < 16; ++i)
                    same = same &&
                           s.dram.read_byte(DMA_DRAM + uint64_t(beat) * 16 + i) == payload[beat][i];
            } else {
                same = get_row(dut, dma_buf, DMA_ROW + beat) == payload[beat];
            }
            if (same) ++done;
        }
        return done;
    };
    auto accum_rows = [&] {
        std::array<Row, 64> rows;
        for (int row = 0; row < 64; ++row) rows[row] = get_row(dut, BUF_ACCUM_ID, DST_ROW + row);
        return rows;
    };

    // fault_at_halt only: the cycle in which the fetch of the HALT was accepted
    // on AXI. PC 7 shares its 16-byte beat with the STORE at PC 6, and a STORE
    // invalidates the fetch buffer, so in both fetch modes that is the SECOND
    // read of the beat.
    const uint64_t halt_beat = ((prog.size() - 1) * 8) & ~uint64_t(15);
    size_t reads_seen = 0;
    int halt_beat_reads = 0, halt_ar_cycle = -1;

    s.start();
    int end_cycle = -1;
    Row post_sys_row{}, post_dma_row{};  // contents right after the collision edge
    for (o.cycle = 0; o.cycle < RUN_LIMIT; ++o.cycle) {
        tick_with_negedge_observer(dut, s.dram, observe);
        for (const auto& reads = s.dram.read_addr_log(); reads_seen < reads.size(); ++reads_seen)
            if (reads[reads_seen] == halt_beat && ++halt_beat_reads == 2) halt_ar_cycle = o.cycle;
        const uint64_t same_now = root->taccel_top__DOT__obs_dma_sys_coaccess_same_buf_q;
        const uint64_t diff_now = root->taccel_top__DOT__obs_dma_sys_coaccess_diff_buf_q;
        if (same_now != o.same_buf && o.first < 0) {
            o.first = o.cycle;
            if (o.intended) {
                post_sys_row = get_row(dut, s_buf, int(o.sys_row));
                post_dma_row = get_row(dut, s_buf, int(o.a_row));
            }
        }
        o.same_buf = same_now;
        o.diff_buf = diff_now;
        if (dut->done || dut->fault) {
            end_cycle = o.cycle;
            break;
        }
    }
    if (end_cycle < 0) TEST_FAIL(name, "timeout: neither done nor fault");
    // Before HALT became a barrier `done` rose here, ahead of the collision
    // (by ~55 cycles for the ACCUM drain), and the fault latched inside
    // taccel_top never reached the outputs.
    if (variant == Variant::CollideAtHalt && dut->done)
        TEST_FAIL(name, "done instead of the collision fault: the HALT did not wait for the DMA "
                        "and the systolic engine, or dropped the fault they raised");

    const uint64_t lost       = root->taccel_top__DOT__obs_sys_porta_lost_q;
    const uint64_t lost_wr    = root->taccel_top__DOT__obs_sys_porta_lost_wr_q;
    const uint64_t lost_abuf  = root->taccel_top__DOT__obs_sys_porta_lost_abuf_q;
    const uint64_t lost_wbuf  = root->taccel_top__DOT__obs_sys_porta_lost_wbuf_q;
    const uint64_t lost_accum = root->taccel_top__DOT__obs_sys_porta_lost_accum_q;
    const uint64_t lost_drain = root->taccel_top__DOT__obs_sys_porta_lost_drain_q;
    const uint64_t cobusy     = root->taccel_top__DOT__obs_dma_sys_cobusy_cycles_q;
    const uint64_t sys_abuf   = root->taccel_top__DOT__obs_sys_a_abuf_cycles_q;
    const uint64_t dma_abuf   = root->taccel_top__DOT__obs_dma_a_abuf_cycles_q;

    if (!collide) {
        // ---- control: same two instructions, no same-cycle same-buffer use ----
        if (!dut->done || dut->fault || dut->fault_code != 0)
            TEST_FAIL(name, "control did not halt cleanly");
        if (o.first >= 0 || o.same_buf != 0 || lost != 0 ||
            root->taccel_top__DOT__obs_fault_valid_q)
            TEST_FAIL(name, "control unexpectedly overlapped on one buffer");
        if (variant == Variant::OtherBuffer) {
            // The engines must really share cycles, or "no fault" proves nothing.
            if (o.diff_buf == 0 || cobusy == 0)
                TEST_FAIL(name, "DMA and systolic never used their A-class ports in one cycle");
        } else {
            // Same buffer on both channels, but strictly one after the other.
            if (o.diff_buf != 0 || cobusy != 0)
                TEST_FAIL(name, "SYNC(systolic) did not separate the two engines");
            // Both really used the shared buffer. For ACCUM the data checks
            // below prove it; ABUF also has per-engine cycle counters.
            if (s_buf == BUF_ABUF_ID && (sys_abuf < 16 || dma_abuf < uint64_t(beats)))
                TEST_FAIL(name, "the two engines did not both use the shared buffer");
        }
        for (int row = 0; row < 64; ++row)
            if (get_row(dut, BUF_ACCUM_ID, DST_ROW + row) != want_c[row])
                TEST_FAIL(name, "MATMUL product mismatch");
        if (dma_beats_done() != beats)
            TEST_FAIL(name, shape.dma_is_store ? "STORE payload mismatch" : "LOAD payload mismatch");
        if (get_row(dut, BUF_WBUF_ID, SIDE_ROW) != side_data)
            TEST_FAIL(name, "instruction after the SYNC did not execute");
        TEST_PASS(name);
        return;
    }

    // ---- (a) the same-cycle, same-buffer overlap really happened ----
    if (o.first < 0)
        TEST_FAIL(name, "no same-cycle same-buffer Port A / Port S overlap occurred");
    if (!o.intended)
        TEST_FAIL(name, "overlap is not on the intended buffer / systolic phase / DMA rows");

    // ---- fault_at_halt: the HALT had been decoded before the collision ----
    // (AR, AXI latency 2, capture, ISSUE: an idle HALT retires 4 edges after
    // its AR; here it must have been waiting in ISSUE for some cycles.)
    if (variant == Variant::CollideAtHalt &&
        (halt_ar_cycle < 0 || o.first < halt_ar_cycle + HALT_DECODED_MARGIN))
        TEST_FAIL(name, "fixture: the HALT had not been issued when the collision happened");

    // ---- (b)+(c) fault state and code, raised by exactly that cycle ----
    if (!dut->fault)
        TEST_FAIL(name, "Port A and Port S used one buffer in one cycle but no fault was raised");
    if (dut->done) TEST_FAIL(name, "done asserted together with fault");
    if (end_cycle != o.first)
        TEST_FAIL(name, "fault did not rise on the clock edge of the first overlap");
    if (dut->fault_code != FAULT_SRAM_OOB)
        TEST_FAIL(name, "expected fault_code=3 (FAULT_SRAM_OOB)");
    // The DUT's own record of the denied access (derived from s_collision).
    if (lost != 1 || o.same_buf != 1)
        TEST_FAIL(name, "DUT did not record exactly one denied Port-S access at the fault");
    if (lost_wr != uint64_t(shape.sys_write) || lost_drain != uint64_t(shape.sys_write) ||
        lost_accum != uint64_t(shape.sys_write) || lost_abuf != uint64_t(!shape.sys_write) ||
        lost_wbuf != 0)
        TEST_FAIL(name, "denied Port-S access recorded in the wrong bucket");
    if (!root->taccel_top__DOT__obs_fault_valid_q ||
        root->taccel_top__DOT__obs_fault_source_q != OBS_FAULT_SRC_SRAM ||
        root->taccel_top__DOT__obs_fault_code_q != FAULT_SRAM_OOB ||
        root->taccel_top__DOT__obs_fault_pc_q != MATMUL_PC ||
        root->taccel_top__DOT__obs_fault_opcode_q != OPCODE_MATMUL)
        TEST_FAIL(name, "fault context is not {SRAM, code 3, the MATMUL}");

    // ---- which side kept the port: A wins, S is dropped ----
    const int first_beat = int(o.a_row) - DMA_ROW;
    if (!shape.dma_is_store &&
        (o.pre_dma_row != fill_row(s_buf, int(o.a_row)) || post_dma_row != payload[first_beat]))
        TEST_FAIL(name, "channel A (DMA) write of the collision cycle did not land");
    if (shape.sys_write &&
        (o.pre_sys_row != fill_row(s_buf, int(o.sys_row)) || post_sys_row != o.pre_sys_row))
        TEST_FAIL(name, "channel S (systolic) write of the collision cycle was not dropped");

    // ---- (d) sticky fault, nothing further is issued ----
    const uint64_t retired_at_fault = root->taccel_top__DOT__obs_retired_insn_count_q;
    if (retired_at_fault != insns_before_sync)
        TEST_FAIL(name, "unexpected number of instructions retired before the fault");
    const int      dma_done_at_fault  = dma_beats_done();
    const auto     accum_at_fault     = accum_rows();
    const uint64_t w_beats_at_fault   = o.axi_w_beats;
    const uint64_t sys_busy_at_fault  = o.sys_busy_cycles;
    for (int i = 0; i < POST_FAULT_CYCLES; ++i) {
        ++o.cycle;
        tick_with_negedge_observer(dut, s.dram, observe);
        if (!dut->fault || dut->done || dut->fault_code != FAULT_SRAM_OOB)
            TEST_FAIL(name, "fault state or fault code is not sticky");
    }
    if (root->taccel_top__DOT__obs_retired_insn_count_q != retired_at_fault)
        TEST_FAIL(name, "an instruction retired after the fault");
    if (get_row(dut, BUF_WBUF_ID, SIDE_ROW) != side_fill)
        TEST_FAIL(name, "the instruction after the fault still executed");
    for (uint64_t addr : s.dram.read_addr_log())
        if (addr == SIDE_DRAM)
            TEST_FAIL(name, "the instruction after the fault still issued its DMA read");
    // For a STORE the only trace of what channel A read in the collision cycle
    // is the W beat it sends afterwards. This check therefore relies on the DMA
    // finishing its in-flight transfer after fault=1 (see the INFO line); if
    // the design is changed to stop the DMA on a fault, drop or rework it.
    if (shape.dma_is_store)
        for (int i = 0; i < 16; ++i)
            if (s.dram.read_byte(DMA_DRAM + uint64_t(first_beat) * 16 + i) != payload[first_beat][i])
                TEST_FAIL(name, "channel A (DMA) read of the collision cycle returned wrong data");

    // Characterisation only (not asserted): what the two engines, which the
    // fault does not stop, did to memory afterwards.
    const auto accum_final = accum_rows();
    int bad_product_rows = 0, accum_changed_after_fault = 0;
    for (int row = 0; row < 64; ++row) {
        if (accum_final[row] != want_c[row]) ++bad_product_rows;
        if (accum_final[row] != accum_at_fault[row]) ++accum_changed_after_fault;
    }
    const int t0 = o.sys_busy_first - 1;  // sys_busy rises the cycle after the issue
    if (variant == Variant::CollideAtHalt)
        std::printf("INFO: %s: HALT fetched at T0+%d, i.e. %d cycles before the collision\n", name,
                    halt_ar_cycle - (o.sys_busy_first - 1), o.first - halt_ar_cycle);
    std::printf("INFO: %s: MATMUL issued at T0=%d; first overlap and fault edge at T0+%d "
                "(systolic %s row %u, DMA beat %d %s row %u). After fault=1: systolic busy for %llu "
                "more cycles, ACCUM rows rewritten=%d, DMA beats %d -> %d of %d, AXI W beats=%llu. "
                "Final ACCUM rows != A*B: %d/64\n",
                name, t0, o.first - t0, shape.sys_write ? "write" : "read", o.sys_row, first_beat,
                shape.dma_is_store ? "read" : "write", o.a_row,
                static_cast<unsigned long long>(o.sys_busy_cycles - sys_busy_at_fault),
                accum_changed_after_fault, dma_done_at_fault, dma_beats_done(), beats,
                static_cast<unsigned long long>(o.axi_w_beats - w_beats_at_fault),
                bad_product_rows);
    std::fflush(stdout);
    TEST_PASS(name);
}

}  // namespace port_collision

static void test_port_a_port_s_collision() {
    using port_collision::Shape;
    using port_collision::Variant;
    const Shape shapes[] = {
        {"load_vs_src2_read",    false, false},
        {"load_vs_accum_drain",  false, true},
        {"store_vs_src2_read",   true,  false},
        {"store_vs_accum_drain", true,  true},
    };
    for (const Shape& shape : shapes) {
        port_collision::run_case(shape, Variant::Collide);
        port_collision::run_case(shape, Variant::OtherBuffer);
        port_collision::run_case(shape, Variant::AfterSync);
    }
}

// ============================================================================
// HALT / done contract (control_unit.sv, OP_HALT arm of S_ISSUE)
// ============================================================================
//
//   * HALT is an implicit full barrier. It retires, and `done` rises, only when
//     the DMA, the systolic engine, the SFU and the helper are all idle, so
//     `done` means that every side effect of the program is complete (what
//     "halted" means in the golden model).
//   * A fault raised by an engine that was still in flight when the HALT was
//     decoded is reported: fault=1 with its code and context; `done` never
//     rises and the HALT does not retire.
//   * With every engine already idle a HALT costs no extra cycle: it retires in
//     the cycle a NOP in its place would, and the cycle counts of the RTL
//     before the HALT barrier existed (pinned below per fetch mode) still hold.
//
// Before the barrier, HALT entered the terminal state at once: `done` rose with
// transfers and MATMULs still running, and a fault they raised afterwards was
// latched inside taccel_top but never reached `fault` / `fault_code`
// (port_collision_fault_at_halt_store_vs_accum_drain is that reproducer).
//
// Every in-flight case proves that it is not vacuous: the HALT is alone in its
// 16-byte fetch beat (even PC), so its fetch is one AXI AR, and that AR must be
// accepted at least IN_FLIGHT_MARGIN cycles before the engine finishes (an idle
// HALT is issued 4 cycles after its AR with the slave model's latency of 2).
//
// `Vtaccel_top --halt-case <name>` runs ONE case of this group and nothing
// else. TEST_FAIL exits at the first red case, so a negative control needs it
// to show each case going red on its own.
namespace halt_contract {

using port_collision::Row;
using port_collision::fill_row;
using port_collision::get_row;

constexpr int RUN_LIMIT         = 4000;  // cycles; the longest case takes < 500
constexpr int IN_FLIGHT_MARGIN  = 16;
constexpr int POST_DONE_CYCLES  = 64;
constexpr unsigned OPCODE_STORE      = 0x08;
constexpr unsigned FAULT_DRAM_OOB    = 2;
constexpr unsigned OBS_FAULT_SRC_DMA = 2;

// Cycle N is the N-th clock edge after the start pulse (0-based). "At cycle N"
// below means: as sampled right after that edge.
struct Trace {
    int end_cycle           = -1;  // first cycle with done or fault
    int halt_ar_cycle       = -1;  // the fetch AR of the HALT's beat was accepted
    int complete_cycle      = -1;  // first cycle at which the side effects were complete
    int last_sys_busy_cycle = -1;  // last cycle at which sys_busy was 1
    int last_b_cycle        = -1;  // edge that sampled the last AXI B handshake
    int retire_cycle        = -1;  // edge that retired the instruction at the watched PC
    int w_beats = 0, b_resps = 0, sys_busy_cycles = 0;
};

// Starts the loaded program and runs to the first done/fault. `watch_pc` is the
// PC of the HALT (or of the NOP standing in for it); `complete()` is polled
// after every clock edge.
template <typename Complete>
static Trace run_to_end(SimHarness& s, unsigned watch_pc, Complete&& complete) {
    Trace t;
    Vtaccel_top* dut = s.dut.get();
    const auto* root = dut->rootp;
    const uint64_t watch_beat = (uint64_t(watch_pc) * 8) & ~uint64_t(15);
    size_t reads_seen = 0;
    int cycle = 0;
    auto observe = [&] {  // negedge: the handshakes the coming clock edge samples
        if (dut->m_axi_w_valid && dut->m_axi_w_ready) ++t.w_beats;
        if (dut->m_axi_b_valid && dut->m_axi_b_ready) {
            ++t.b_resps;
            t.last_b_cycle = cycle;
        }
    };
    s.start();
    for (; cycle < RUN_LIMIT; ++cycle) {
        tick_with_negedge_observer(dut, s.dram, observe);
        const auto& reads = s.dram.read_addr_log();
        for (; reads_seen < reads.size(); ++reads_seen)
            if (reads[reads_seen] == watch_beat && t.halt_ar_cycle < 0) t.halt_ar_cycle = cycle;
        if (root->taccel_top__DOT__sys_busy) {
            ++t.sys_busy_cycles;
            t.last_sys_busy_cycle = cycle;
        }
        if (t.retire_cycle < 0 && root->taccel_top__DOT__obs_retire_pulse_w &&
            root->taccel_top__DOT__obs_retire_pc_w == watch_pc)
            t.retire_cycle = cycle;
        if (t.complete_cycle < 0 && complete()) t.complete_cycle = cycle;
        if (dut->done || dut->fault) {
            t.end_cycle = cycle;
            break;
        }
    }
    return t;
}

// `done` is terminal and nothing moves after it: no AXI request, no systolic
// activity, no change to the memory the program wrote.
template <typename Complete>
static void expect_quiet_after_done(const char* name, SimHarness& s, Complete&& complete) {
    Vtaccel_top* dut = s.dut.get();
    for (int i = 0; i < POST_DONE_CYCLES; ++i) {
        bool axi_request = false;
        tick_with_negedge_observer(dut, s.dram, [&] {
            axi_request = dut->m_axi_ar_valid || dut->m_axi_aw_valid || dut->m_axi_w_valid;
        });
        if (!dut->done || dut->fault || dut->fault_code != 0)
            TEST_FAIL(name, "done is not sticky, or a fault appeared after done");
        if (axi_request) TEST_FAIL(name, "an AXI request was issued after done");
        if (dut->rootp->taccel_top__DOT__sys_busy)
            TEST_FAIL(name, "the systolic engine was busy after done");
        if (!complete()) TEST_FAIL(name, "memory changed after done");
    }
}

static void expect_in_flight(const char* name, const Trace& t, int engine_end_cycle) {
    if (t.halt_ar_cycle < 0) TEST_FAIL(name, "fixture: the fetch of the HALT was not observed");
    if (engine_end_cycle < t.halt_ar_cycle + IN_FLIGHT_MARGIN)
        TEST_FAIL(name, "fixture: the engine was not in flight when the HALT was issued");
}

// ---- fixtures: one asynchronous operation each, with an exact expected result ----

// DMA, 40 beats that start 8 beats below a 4 KiB boundary: two AXI bursts
// (8 + 32), so "the transfer completed" is more than "a burst completed".
struct DmaFixture {
    static constexpr int BEATS = 40;
    static constexpr int ROW   = 96;
    const bool     is_store;
    const int      buf  = is_store ? BUF_WBUF_ID : BUF_ABUF_ID;
    const uint64_t dram = is_store ? 0x700F80 : 0x720F80;
    std::vector<Row> payload = std::vector<Row>(BEATS);

    explicit DmaFixture(bool store) : is_store(store) {}

    void setup(const char* name, SimHarness& s) {
        for (int beat = 0; beat < BEATS; ++beat) {
            const uint64_t addr = dram + uint64_t(beat) * 16;
            for (int i = 0; i < 16; ++i) payload[beat][i] = strict_source_byte(addr + i);
            const Row fill = fill_row(buf, ROW + beat);
            if (fill == payload[beat]) TEST_FAIL(name, "fixture: DMA background equals the payload");
            if (is_store) {
                sram_write_row(s.dut.get(), buf, ROW + beat, payload[beat].data());
                s.dram.write_bytes(addr, fill.data(), 16);
            } else {
                s.dram.write_bytes(addr, payload[beat].data(), 16);
                sram_write_row(s.dut.get(), buf, ROW + beat, fill.data());
            }
        }
    }
    uint64_t insn() const {
        return is_store ? insn::STORE(buf, ROW, BEATS, 0, 0) : insn::LOAD(buf, ROW, BEATS, 0, 0);
    }
    unsigned bursts() const { return unsigned(expected_burst_log(dram, BEATS * 16, BEATS * 16).size()); }
    bool complete(SimHarness& s) const {
        for (int beat = 0; beat < BEATS; ++beat) {
            if (is_store) {
                for (int i = 0; i < 16; ++i)
                    if (s.dram.read_byte(dram + uint64_t(beat) * 16 + i) != payload[beat][i]) return false;
            } else if (get_row(s.dut.get(), buf, ROW + beat) != payload[beat]) {
                return false;
            }
        }
        return true;
    }
    // [0..1] SET_ADDR R0   [2] NOP   [3] LOAD|STORE   then `tail` from the even PC 4.
    std::vector<uint64_t> program(std::vector<uint64_t> tail) const {
        std::vector<uint64_t> prog = {insn::SET_ADDR_LO(0, uint32_t(dram)), insn::SET_ADDR_HI(0, 0),
                                      insn::NOP(), insn()};
        prog.insert(prog.end(), tail.begin(), tail.end());
        return prog;
    }
};

// Systolic: the 16x16 INT8 MATMUL of the port-collision tests, ABUF x WBUF -> ACCUM.
struct MatmulFixture {
    Row want_c[64];

    void setup(const char* name, SimHarness& s) {
        using namespace port_collision;
        for (int r = 0; r < 16; ++r) {
            Row a_row{}, b_row{};
            for (int k = 0; k < 16; ++k) {
                a_row[k] = uint8_t(mat_a(r, k));
                b_row[k] = uint8_t(mat_b(r, k));
            }
            sram_write_row(s.dut.get(), BUF_ABUF_ID, SRC1_ROW + r, a_row.data());
            sram_write_row(s.dut.get(), BUF_WBUF_ID, SRC2_ROW + r, b_row.data());
            for (int j = 0; j < 16; ++j) {
                int32_t acc = 0;
                for (int k = 0; k < 16; ++k) acc += mat_a(r, k) * mat_b(k, j);
                for (int byte = 0; byte < 4; ++byte)
                    want_c[r * 4 + j / 4][(j % 4) * 4 + byte] = uint8_t(uint32_t(acc) >> (8 * byte));
            }
        }
        for (int row = 0; row < 64; ++row) {
            const Row fill = fill_row(BUF_ACCUM_ID, DST_ROW + row);
            if (fill == want_c[row]) TEST_FAIL(name, "fixture: ACCUM background equals the product");
            sram_write_row(s.dut.get(), BUF_ACCUM_ID, DST_ROW + row, fill.data());
        }
    }
    bool complete(SimHarness& s) const {
        for (int row = 0; row < 64; ++row)
            if (get_row(s.dut.get(), BUF_ACCUM_ID, port_collision::DST_ROW + row) != want_c[row])
                return false;
        return true;
    }
    // [0] CONFIG_TILE 1x1x1   [1] MATMUL   then `tail` from the even PC 2.
    static std::vector<uint64_t> program(std::vector<uint64_t> tail) {
        using namespace port_collision;
        std::vector<uint64_t> prog = {
            insn::CONFIG_TILE(1, 1, 1),
            insn::MATMUL(BUF_ABUF_ID, SRC1_ROW, BUF_WBUF_ID, SRC2_ROW, BUF_ACCUM_ID, DST_ROW, 0)};
        prog.insert(prog.end(), tail.begin(), tail.end());
        return prog;
    }
};

// SFU: VADD_FP32 over one 16x16 FP16 tile (32 rows per operand), all in ABUF.
// Operands are small positive integers, so every sum is exact in FP16 and the
// expected tile needs no rounding model.
struct SfuFixture {
    static constexpr int S1_ROW = 0, S2_ROW = 64, DST_ROW = 128, ROWS = 32;
    std::vector<uint8_t> want = std::vector<uint8_t>(ROWS * 16);

    static uint16_t fp16_of_int(unsigned v) {  // exact for 0 < v < 2048
        int e = 0;
        while ((v >> (e + 1)) != 0) ++e;
        return uint16_t(((e + 15) << 10) | ((v << (10 - e)) & 0x3FF));
    }
    void setup(const char* name, SimHarness& s) {
        std::vector<uint8_t> a(ROWS * 16), b(ROWS * 16);
        for (unsigned i = 0; i < unsigned(ROWS) * 8; ++i) {
            const unsigned va = 1 + (i * 5) % 40, vb = 1 + (i * 11) % 37;
            const uint16_t ha = fp16_of_int(va), hb = fp16_of_int(vb), hs = fp16_of_int(va + vb);
            a[2 * i] = uint8_t(ha);    a[2 * i + 1] = uint8_t(ha >> 8);
            b[2 * i] = uint8_t(hb);    b[2 * i + 1] = uint8_t(hb >> 8);
            want[2 * i] = uint8_t(hs); want[2 * i + 1] = uint8_t(hs >> 8);
        }
        tbutil::sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(S1_ROW) * 16, a);
        tbutil::sram_write_bytes(s.dut.get(), BUF_ABUF_ID, size_t(S2_ROW) * 16, b);
        for (int row = 0; row < ROWS; ++row) {
            const Row fill = fill_row(BUF_ABUF_ID, DST_ROW + row);
            if (std::memcmp(fill.data(), want.data() + row * 16, 16) == 0)
                TEST_FAIL(name, "fixture: SFU background equals the sum");
            sram_write_row(s.dut.get(), BUF_ABUF_ID, DST_ROW + row, fill.data());
        }
    }
    bool complete(SimHarness& s) const {
        return tbutil::sram_read_bytes(s.dut.get(), BUF_ABUF_ID, size_t(DST_ROW) * 16, want.size()) == want;
    }
    // [0] CONFIG_TILE 1x1x1   [1] VADD_FP32 (flags=1: FP16 storage)   then `tail` from the even PC 2.
    static std::vector<uint64_t> program(std::vector<uint64_t> tail) {
        std::vector<uint64_t> prog = {
            insn::CONFIG_TILE(1, 1, 1),
            insn::R_TYPE(0x19, BUF_ABUF_ID, S1_ROW, BUF_ABUF_ID, S2_ROW, BUF_ABUF_ID, DST_ROW, 0, 1)};
        prog.insert(prog.end(), tail.begin(), tail.end());
        return prog;
    }
};

// ---- HALT issued while an engine is in flight, no SYNC ----

// DMA: `done` rises exactly one cycle after the transfer ended, i.e. after the
// B response of the last STORE burst / the last R beat of the LOAD.
static void case_dma_in_flight(const char* name, bool is_store) {
    SimHarness s;
    Vtaccel_top* dut = s.dut.get();
    DmaFixture fx(is_store);
    fx.setup(name, s);
    const std::vector<uint64_t> prog = fx.program({insn::HALT()});
    s.load(prog);
    const Trace t = run_to_end(s, unsigned(prog.size() - 1), [&] { return fx.complete(s); });

    if (t.end_cycle < 0) TEST_FAIL(name, "timeout: neither done nor fault");
    if (!dut->done || dut->fault || dut->fault_code != 0) TEST_FAIL(name, "did not halt cleanly");
    if (!fx.complete(s))
        TEST_FAIL(name, "done asserted before the transfer finished: destination is incomplete");
    const int engine_end = is_store ? t.last_b_cycle : t.complete_cycle;
    expect_in_flight(name, t, engine_end);
    if (is_store && (t.w_beats != DmaFixture::BEATS || unsigned(t.b_resps) != fx.bursts() ||
                     t.complete_cycle > t.last_b_cycle))
        TEST_FAIL(name, "STORE did not finish with all W beats and B responses before done");
    if (t.end_cycle != engine_end + 1)
        TEST_FAIL(name, "done did not rise exactly one cycle after the DMA went idle");
    if (t.retire_cycle != t.end_cycle ||
        dut->rootp->taccel_top__DOT__obs_retired_insn_count_q != prog.size() - 1)
        TEST_FAIL(name, "the HALT did not retire on the clock edge that raised done");
    std::printf("INFO: %s: HALT fetched at cycle %d, %d-beat %s (%u bursts) ended at cycle %d, "
                "done at cycle %d\n", name, t.halt_ar_cycle, DmaFixture::BEATS,
                is_store ? "STORE" : "LOAD", fx.bursts(), engine_end, t.end_cycle);
    std::fflush(stdout);
    expect_quiet_after_done(name, s, [&] { return fx.complete(s); });
    TEST_PASS(name);
}

// Systolic: `done` rises exactly one cycle after sys_busy fell, with the whole
// product in ACCUM.
static void case_matmul_in_flight(const char* name) {
    SimHarness s;
    Vtaccel_top* dut = s.dut.get();
    MatmulFixture fx;
    fx.setup(name, s);
    const std::vector<uint64_t> prog = MatmulFixture::program({insn::HALT()});
    s.load(prog);
    const Trace t = run_to_end(s, unsigned(prog.size() - 1), [&] { return fx.complete(s); });

    if (t.end_cycle < 0) TEST_FAIL(name, "timeout: neither done nor fault");
    if (!dut->done || dut->fault || dut->fault_code != 0) TEST_FAIL(name, "did not halt cleanly");
    if (dut->rootp->taccel_top__DOT__sys_busy)
        TEST_FAIL(name, "done asserted while the systolic engine was still busy");
    if (!fx.complete(s)) TEST_FAIL(name, "done asserted before the product was complete in ACCUM");
    if (t.sys_busy_cycles < 64) TEST_FAIL(name, "fixture: the MATMUL did not run");
    expect_in_flight(name, t, t.last_sys_busy_cycle);
    // sys_busy is last 1 at cycle N, 0 at N+1 (the HALT in ISSUE sees it), done at N+2.
    if (t.end_cycle != t.last_sys_busy_cycle + 2 || t.complete_cycle > t.last_sys_busy_cycle + 1)
        TEST_FAIL(name, "done did not rise exactly one cycle after the systolic engine went idle");
    if (t.retire_cycle != t.end_cycle ||
        dut->rootp->taccel_top__DOT__obs_retired_insn_count_q != prog.size() - 1)
        TEST_FAIL(name, "the HALT did not retire on the clock edge that raised done");
    std::printf("INFO: %s: HALT fetched at cycle %d, MATMUL busy for %d cycles until cycle %d, "
                "done at cycle %d\n", name, t.halt_ar_cycle, t.sys_busy_cycles,
                t.last_sys_busy_cycle, t.end_cycle);
    std::fflush(stdout);
    expect_quiet_after_done(name, s, [&] { return fx.complete(s); });
    TEST_PASS(name);
}

// SFU: sfu_busy is not a public signal, so completion is taken from memory.
static void case_sfu_in_flight(const char* name) {
    SimHarness s;
    Vtaccel_top* dut = s.dut.get();
    SfuFixture fx;
    fx.setup(name, s);
    const std::vector<uint64_t> prog = SfuFixture::program({insn::HALT()});
    s.load(prog);
    const Trace t = run_to_end(s, unsigned(prog.size() - 1), [&] { return fx.complete(s); });

    if (t.end_cycle < 0) TEST_FAIL(name, "timeout: neither done nor fault");
    if (!dut->done || dut->fault || dut->fault_code != 0) TEST_FAIL(name, "did not halt cleanly");
    if (!fx.complete(s)) TEST_FAIL(name, "done asserted before the SFU wrote its whole result");
    expect_in_flight(name, t, t.complete_cycle);
    if (t.retire_cycle != t.end_cycle ||
        dut->rootp->taccel_top__DOT__obs_retired_insn_count_q != prog.size() - 1)
        TEST_FAIL(name, "the HALT did not retire on the clock edge that raised done");
    std::printf("INFO: %s: HALT fetched at cycle %d, VADD_FP32 result complete at cycle %d, "
                "done at cycle %d\n", name, t.halt_ar_cycle, t.complete_cycle, t.end_cycle);
    std::fflush(stdout);
    expect_quiet_after_done(name, s, [&] { return fx.complete(s); });
    TEST_PASS(name);
}

// A second fault source behind a HALT: the last B response of the in-flight
// STORE is SLVERR. (The Port A / Port S collision is covered by the
// port_collision_fault_at_halt_* cases.)
static void case_dma_fault_in_flight(const char* name) {
    SimHarness s;
    Vtaccel_top* dut = s.dut.get();
    const auto* root = dut->rootp;
    DmaFixture fx(true);
    fx.setup(name, s);
    const std::vector<uint64_t> prog = fx.program({insn::HALT()});
    const unsigned store_pc = unsigned(prog.size() - 2);
    s.load(prog);
    s.dram.inject_bresp_at(fx.bursts() - 1, 2);
    const Trace t = run_to_end(s, unsigned(prog.size() - 1), [] { return false; });

    if (t.end_cycle < 0) TEST_FAIL(name, "timeout: neither done nor fault");
    if (dut->done)
        TEST_FAIL(name, "HALT asserted done while the STORE that then faulted was still running");
    if (!dut->fault || dut->fault_code != FAULT_DRAM_OOB)
        TEST_FAIL(name, "expected fault=1 with fault_code=2 (FAULT_DRAM_OOB)");
    if (unsigned(t.b_resps) != fx.bursts()) TEST_FAIL(name, "fixture: the faulting B response was not the last");
    expect_in_flight(name, t, t.last_b_cycle);
    // B sampled at cycle N: the DMA is in D_FAULT at N, the control FSM at N+1.
    if (t.end_cycle != t.last_b_cycle + 1)
        TEST_FAIL(name, "fault did not rise one cycle after the DMA entered its fault state");
    if (!root->taccel_top__DOT__obs_fault_valid_q ||
        root->taccel_top__DOT__obs_fault_source_q != OBS_FAULT_SRC_DMA ||
        root->taccel_top__DOT__obs_fault_code_q != FAULT_DRAM_OOB ||
        root->taccel_top__DOT__obs_fault_pc_q != store_pc ||
        root->taccel_top__DOT__obs_fault_opcode_q != OPCODE_STORE)
        TEST_FAIL(name, "fault context is not {DMA, code 2, the STORE}");
    for (int i = 0; i < POST_DONE_CYCLES; ++i) {
        tick(dut, s.dram);
        if (!dut->fault || dut->done || dut->fault_code != FAULT_DRAM_OOB)
            TEST_FAIL(name, "fault state or fault code is not sticky");
    }
    if (t.retire_cycle >= 0 || root->taccel_top__DOT__obs_retired_insn_count_q != prog.size() - 1)
        TEST_FAIL(name, "the HALT retired although the program faulted");
    TEST_PASS(name);
}

// ---- every engine idle at the HALT: timing is what it was before the barrier ----

enum class IdleShape { Nops, StoreSync, MatmulSync, SfuSync, ZeroLengthLoad };

// Clock edge of `done` (0-based, after the start pulse) and taccel_top's run
// cycle counter (the "cycles" of run_program's summary), both measured on the
// RTL as it was BEFORE the HALT barrier. Index: [fetch buffer off, on].
struct IdlePin {
    int      done_cycle[2];
    uint64_t run_cycles[2];
};

static void case_idle(const char* name, IdleShape shape, const IdlePin& pin) {
    DmaFixture    store(true);
    MatmulFixture matmul;
    SfuFixture    sfu;
    int      retire_cycle[2] = {-1, -1};
    int      done_cycle = -1;
    uint64_t run_cycles = 0;
    unsigned fetch_buffer = 0;

    // Run 0: the program. Run 1: the same program with a NOP in the HALT's
    // place (and the HALT one PC later).
    for (int with_nop = 0; with_nop < 2; ++with_nop) {
        SimHarness s;
        Vtaccel_top* dut = s.dut.get();
        const auto* root = dut->rootp;
        std::vector<uint64_t> prog;
        std::function<bool()> complete = [] { return true; };
        switch (shape) {
            case IdleShape::Nops:
                prog = {insn::NOP(), insn::NOP(), insn::NOP(), insn::HALT()};
                break;
            case IdleShape::StoreSync:
                store.setup(name, s);
                prog = store.program({insn::SYNC(0b001), insn::HALT()});
                complete = [&] { return store.complete(s); };
                break;
            case IdleShape::MatmulSync:
                matmul.setup(name, s);
                prog = MatmulFixture::program({insn::SYNC(0b010), insn::HALT()});
                complete = [&] { return matmul.complete(s); };
                break;
            case IdleShape::SfuSync:
                sfu.setup(name, s);
                prog = SfuFixture::program({insn::SYNC(0b100), insn::HALT()});
                complete = [&] { return sfu.complete(s); };
                break;
            case IdleShape::ZeroLengthLoad:
                // The tightest idle HALT there is. A zero-length LOAD keeps the
                // DMA busy for exactly one cycle (its dispatch check) and does
                // not invalidate the fetch buffer, so with the buffer the HALT
                // at odd PC 3 is in ISSUE in the very next cycle: the DMA went
                // idle on the clock edge that brought the HALT there. A busy
                // summary that lags by one cycle (e.g. a registered one) holds
                // this HALT back.
                prog = {insn::SET_ADDR_LO(0, 0x740000), insn::SET_ADDR_HI(0, 0),
                        insn::LOAD(BUF_ABUF_ID, 0, 0, 0, 0), insn::HALT()};
                break;
        }
        const unsigned halt_pc = unsigned(prog.size() - 1);
        if (with_nop) {
            prog.back() = insn::NOP();
            prog.push_back(insn::HALT());
        }
        s.load(prog);
        const Trace t = run_to_end(s, halt_pc, complete);
        if (t.end_cycle < 0 || !dut->done || dut->fault || dut->fault_code != 0)
            TEST_FAIL(name, "did not halt cleanly");
        if (!complete()) TEST_FAIL(name, "fixture: the operation before the HALT did not complete");
        retire_cycle[with_nop] = t.retire_cycle;
        if (with_nop) continue;

        done_cycle = t.end_cycle;
        // The engine went idle at an earlier clock edge than the one that
        // retired the HALT (for the in-flight cases it is the edge before).
        if ((shape == IdleShape::StoreSync && t.last_b_cycle + 1 >= t.retire_cycle) ||
            (shape == IdleShape::MatmulSync && t.last_sys_busy_cycle + 2 >= t.retire_cycle) ||
            (shape == IdleShape::SfuSync && t.complete_cycle + 1 >= t.retire_cycle))
            TEST_FAIL(name, "fixture: the engine was not idle when the HALT was issued");
        expect_quiet_after_done(name, s, complete);  // also lets the run counters settle
        run_cycles   = root->taccel_top__DOT__obs_cycle_count_q;
        fetch_buffer = root->taccel_top__DOT__obs_fetch_buffer_enable_w;
        if (root->taccel_top__DOT__obs_retired_insn_count_q != prog.size())
            TEST_FAIL(name, "unexpected number of retired instructions");
    }

    if (retire_cycle[0] < 0 || retire_cycle[1] < 0) TEST_FAIL(name, "retirement was not observed");
    if (retire_cycle[0] != done_cycle)
        TEST_FAIL(name, "done did not rise on the clock edge that retired the HALT");
    if (retire_cycle[0] != retire_cycle[1])
        TEST_FAIL(name, "a HALT with idle engines did not retire in the cycle a NOP in its place does");
    std::printf("INFO: %s: done at cycle %d, run cycles %llu (fetch_buffer=%u)\n", name, done_cycle,
                static_cast<unsigned long long>(run_cycles), fetch_buffer);
    std::fflush(stdout);
    if (done_cycle != pin.done_cycle[fetch_buffer] || run_cycles != pin.run_cycles[fetch_buffer])
        TEST_FAIL(name, "done timing with idle engines differs from the RTL before the HALT barrier");
    TEST_PASS(name);
}

}  // namespace halt_contract

// Runs every case of the HALT / done contract, or only the one named `only`.
// Returns the number of cases run.
static int test_halt_contract(const char* only) {
    using namespace halt_contract;
    using port_collision::Shape;
    using port_collision::Variant;
    // Only the STORE colliders: a one-burst LOAD keeps the shared AXI read
    // channel, so the HALT behind it is not even fetched before the collision
    // and the fault is taken in S_FETCH, which never was the problem.
    static const Shape shapes[] = {
        {"store_vs_src2_read",   true, false},
        {"store_vs_accum_drain", true, true},
    };
    std::vector<std::pair<std::string, std::function<void(const char*)>>> cases = {
        // Pins: {done cycle, run cycles} x {fetch buffer off, on}, pre-barrier RTL.
        {"halt_idle_timing_nops",
         [](const char* n) { case_idle(n, IdleShape::Nops, {{22, 14}, {24, 16}}); }},
        {"halt_idle_timing_store_sync",
         [](const char* n) { case_idle(n, IdleShape::StoreSync, {{114, 106}, {116, 108}}); }},
        {"halt_idle_timing_matmul_sync",
         [](const char* n) { case_idle(n, IdleShape::MatmulSync, {{147, 139}, {149, 141}}); }},
        {"halt_idle_timing_sfu_sync",
         [](const char* n) { case_idle(n, IdleShape::SfuSync, {{177, 169}, {179, 171}}); }},
        {"halt_idle_timing_zero_length_load",
         [](const char* n) { case_idle(n, IdleShape::ZeroLengthLoad, {{22, 14}, {24, 16}}); }},
        {"halt_waits_for_inflight_store", [](const char* n) { case_dma_in_flight(n, true); }},
        {"halt_waits_for_inflight_load", [](const char* n) { case_dma_in_flight(n, false); }},
        {"halt_waits_for_inflight_matmul", [](const char* n) { case_matmul_in_flight(n); }},
        {"halt_waits_for_inflight_sfu", [](const char* n) { case_sfu_in_flight(n); }},
        {"halt_reports_inflight_dma_fault", [](const char* n) { case_dma_fault_in_flight(n); }},
    };
    for (const Shape& shape : shapes)
        cases.emplace_back(std::string("port_collision_fault_at_halt_") + shape.tag,
                           [&shape](const char*) {
                               port_collision::run_case(shape, Variant::CollideAtHalt);
                           });
    int ran = 0;
    for (const auto& c : cases) {
        if (only != nullptr && c.first != only) continue;
        c.second(c.first.c_str());
        ++ran;
    }
    if (ran == 0) {
        std::fprintf(stderr, "no HALT-contract case named '%s'; cases:\n", only);
        for (const auto& c : cases) std::fprintf(stderr, "  %s\n", c.first.c_str());
    }
    return ran;
}

// ============================================================================
// main
// ============================================================================
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    // `--halt-case <name>`: run one case of the HALT / done contract group only.
    if (argc > 1 && std::strcmp(argv[1], "--halt-case") == 0) {
        if (argc != 3 || test_halt_contract(argv[2]) == 0) return 2;
        printf("\n%d / %d tests passed\n", tests_pass, tests_run);
        return (tests_pass == tests_run) ? 0 : 1;
    }

    test_load_single_beat();
    test_load_16bytes_to_sram_direct();
    test_store_16bytes_from_sram_direct();
    test_load_multi_beat();
    test_load_to_wbuf();
    test_load_to_accum();
    test_addr_reg_independence();
    test_dram_oob_fault();
    test_store_oob_fault();
    test_load_dispatch_async();
    test_dram_offset();
    test_zero_length_load_noop();
    test_zero_length_store_noop();
    test_large_roundtrip_lengths();
    test_fetch_interleave_between_dma_bursts();
    test_dma_read_faults();
    test_store_bresp_fault();
    test_transpose_load_c16();
    test_transpose_load_c32();
    test_transpose_load_c64();
    test_page_boundaries_with_backpressure();
    test_effective_address_overflow();
    test_split_transpose_response_errors();
    test_store_instruction_coherence();
    test_stalled_store_with_systolic_same_buffer_read();
    test_fetch_counter_ignores_busy_start();
    test_port_a_port_s_collision();
    test_halt_contract(nullptr);

    printf("\n%d / %d tests passed\n", tests_pass, tests_run);
    return (tests_pass == tests_run) ? 0 : 1;
}
