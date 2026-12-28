// Verilator integration tests for the Phase A control/top-level contract.
//
// Tests the fetch → decode → issue pipeline, including:
//   - NOP then HALT: done asserted, no fault
//   - CONFIG_TILE: tile registers updated correctly
//   - SET_SCALE (immediate): scale register updated
//   - SET_ADDR_LO + SET_ADDR_HI: address register composed correctly
//   - SYNC 0b000 (NOP-like): passes without stall
//   - SYNC with all-idle units: completes immediately
//   - Illegal opcode: fault asserted, correct fault code
//   - Remaining legal but unsupported ops: FAULT_UNSUPPORTED_OP
//   - Stage D SFU dispatch / no-config behavior
//   - MATMUL without CONFIG_TILE: FAULT_NO_CONFIG
//   - Fetch / DMA / systolic SRAM fault plumbing
//   - Multi-instruction sequence

#include "Vtaccel_top.h"
#include "verilated.h"
#include "include/testbench.h"

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <memory>

#include "test_runner.h"

// ============================================================================
// Helper: create fresh DUT + DRAM, reset, load program, run
// ============================================================================
using tbutil::SimHarness;

static void expect_fault_program(const char* name,
                                 const std::vector<uint64_t>& prog,
                                 uint32_t expected_fault_code,
                                 int timeout = 5000) {
    SimHarness s;
    s.load(prog);
    s.run(timeout);
    EXPECT(s.dut->fault == 1, "fault should assert");
    EXPECT(s.dut->done == 0, "done should remain 0 on fault");
    EXPECT(s.dut->fault_code == expected_fault_code, "unexpected fault code");
    TEST_PASS(name);
}

// ============================================================================
// Test: NOP → HALT
// ============================================================================
static void test_nop_halt() {
    const char* name = "nop_then_halt";
    SimHarness s;
    s.load({ insn::NOP(), insn::HALT() });
    s.run();
    EXPECT(s.dut->done  == 1, "done should be 1 after HALT");
    EXPECT(s.dut->fault == 0, "no fault expected");
    TEST_PASS(name);
}

// ============================================================================
// Test: Three NOPs then HALT
// ============================================================================
static void test_multi_nop_halt() {
    const char* name = "multi_nop_halt";
    SimHarness s;
    s.load({ insn::NOP(), insn::NOP(), insn::NOP(), insn::HALT() });
    s.run();
    EXPECT(s.dut->done  == 1, "done after 3 NOPs + HALT");
    EXPECT(s.dut->fault == 0, "no fault");
    TEST_PASS(name);
}

// ============================================================================
// Test: HALT immediately (no NOP)
// ============================================================================
static void test_immediate_halt() {
    const char* name = "immediate_halt";
    SimHarness s;
    s.load({ insn::HALT() });
    s.run();
    EXPECT(s.dut->done  == 1, "done on first HALT");
    EXPECT(s.dut->fault == 0, "no fault");
    TEST_PASS(name);
}

// ============================================================================
// Test: CONFIG_TILE registers visible in tile_m / tile_n / tile_k
// ============================================================================
static void test_config_tile() {
    const char* name = "config_tile_registers";
    SimHarness s;
    // CONFIG_TILE M=3, N=7, K=5; then HALT
    s.load({ insn::CONFIG_TILE(3, 7, 5), insn::HALT() });
    s.run();
    EXPECT(s.dut->done == 1, "done after CONFIG_TILE + HALT");
    EXPECT(s.dut->fault == 0, "no fault");
    // Tile registers are exposed via taccel_top → register_file
    // We verify indirectly: MATMUL after CONFIG_TILE should NOT fault
    TEST_PASS(name);
}

// ============================================================================
// Test: CONFIG_TILE → MATMUL → HALT  (MATMUL dispatched, completes immediately
//       with SYNC waiting for completion)
// ============================================================================
static void test_config_tile_then_matmul() {
    const char* name = "config_tile_then_matmul_no_fault";
    SimHarness s;
    s.load({
        insn::CONFIG_TILE(1, 1, 1),
        insn::MATMUL(/*src1*/0, 0, /*src2*/1, 0, /*dst*/2, 0, /*sreg*/0),
        insn::SYNC(0b010),   // wait for systolic (immediately clear since sys_busy=0)
        insn::HALT()
    });
    s.run();
    EXPECT(s.dut->done  == 1, "done");
    EXPECT(s.dut->fault == 0, "MATMUL with valid tile should not fault");
    TEST_PASS(name);
}

// ============================================================================
// Test: SET_SCALE immediate — opcode executes without fault
// ============================================================================
static void test_set_scale() {
    const char* name = "set_scale_immediate";
    SimHarness s;
    // SET_SCALE S0 = 0x3C00 (1.0 FP16), then HALT
    s.load({ insn::SET_SCALE(0, 0x3C00), insn::HALT() });
    s.run();
    EXPECT(s.dut->done  == 1, "done after SET_SCALE + HALT");
    EXPECT(s.dut->fault == 0, "no fault");
    TEST_PASS(name);
}

// ============================================================================
// Test: SET_ADDR_LO + SET_ADDR_HI + HALT
// ============================================================================
static void test_set_addr() {
    const char* name = "set_addr_lo_hi";
    SimHarness s;
    constexpr uint32_t LO = 0x0100000;
    constexpr uint32_t HI = 0x0000123;
    s.load({
        insn::SET_ADDR_LO(0, LO),  // R0[27:0]
        insn::SET_ADDR_HI(0, HI),  // R0[55:28]
        insn::HALT()
    });
    s.run();
    EXPECT(s.dut->done  == 1, "done");
    EXPECT(s.dut->fault == 0, "no fault on SET_ADDR");

    const uint64_t expected = ((uint64_t(HI & 0x0FFFFFFF) << 28) | uint64_t(LO & 0x0FFFFFFF));
    const uint64_t got = uint64_t(s.dut->rootp->taccel_top__DOT__u_regfile__DOT__addr_regs[0])
                         & 0x00FFFFFFFFFFFFFFULL;
    EXPECT(got == expected, "R0 56-bit composition mismatch");
    TEST_PASS(name);
}

// ============================================================================
// Test: SYNC 0b000 (no-op SYNC)
// ============================================================================
static void test_sync_nop() {
    const char* name = "sync_mask_zero";
    SimHarness s;
    s.load({ insn::SYNC(0b000), insn::HALT() });
    s.run();
    EXPECT(s.dut->done  == 1, "done after SYNC(0) + HALT");
    EXPECT(s.dut->fault == 0, "no fault");
    TEST_PASS(name);
}

// ============================================================================
// Test: SYNC 0b111 (all units) — clears immediately since all busy=0
// ============================================================================
static void test_sync_all_idle() {
    const char* name = "sync_all_units_idle";
    SimHarness s;
    s.load({ insn::SYNC(0b111), insn::HALT() });
    s.run(500);
    EXPECT(s.dut->done  == 1, "done after SYNC(7) when all units idle");
    EXPECT(s.dut->fault == 0, "no fault");
    TEST_PASS(name);
}

// ============================================================================
// Test: Illegal opcode 0x1C (SOFTMAX_FP32, the only reserved opcode under
// the frozen gen-2 ISA) → FAULT_ILLEGAL_OP
// ============================================================================
static void test_illegal_opcode() {
    const char* name = "illegal_opcode_fault";
    SimHarness s;
    s.load({ insn::ILLEGAL_OP() });   // 0x1C
    s.run(500);
    EXPECT(s.dut->fault == 1, "fault asserted for illegal opcode");
    EXPECT(s.dut->done  == 0, "done should be 0 on fault");
    EXPECT(s.dut->fault_code == 1, "fault_code = FAULT_ILLEGAL_OP (1)");
    TEST_PASS(name);
}

// ============================================================================
// Retired and reserved opcodes fault with FAULT_ILLEGAL_OP (1), never with
// FAULT_BAD_BUF (5).
//
// software/docs/isa_spec.md, "Fault behavior":
//   1  FAULT_ILLEGAL_OP  Retired/reserved opcode or malformed encoding
//   5  FAULT_BAD_BUF     Buffer ID 0b11
// and the opcode table marks 0x0E 0x0F 0x10 0x12 0x15 0x16 "Retired / Illegal".
// The golden model raises IllegalOpcodeError for them, never IllegalBufferError.
// Until 2026-12-28 control_unit.sv reported FAULT_ILLEGAL_OP only for 0x1C and
// CONFIG_ATTN, so the six retired generation-1 SFU opcodes came out as
// FAULT_BAD_BUF although their buffer fields were legal. The opcode decides:
// a retired opcode is FAULT_ILLEGAL_OP with legal buffer ids and with the
// reserved id 0b11 alike.
// ============================================================================
static void test_retired_opcode_fault_code() {
    static const int ops[] = {0x1C, 0x0E, 0x0F, 0x10, 0x12, 0x15, 0x16};
    char nm[48];
    for (int variant = 0; variant < 2; ++variant)
    for (int op : ops) {
        const int src1_buf = variant ? 3 : 0;   // 3 = the reserved buffer id
        std::snprintf(nm, sizeof(nm), "retired_opcode_0x%02x_illegal_op%s", op,
                      variant ? "_reserved_buf" : "");
        SimHarness s;
        s.load({ insn::CONFIG_TILE(1, 1, 1), insn::R_TYPE(op, src1_buf, 0, 1, 0, 2, 0, 0, 1), insn::HALT() });
        s.run(1000);
        if (s.dut->fault == 1 && s.dut->done == 0 && s.dut->fault_code == 1) {
            TEST_PASS(nm);
        } else {
            std::fprintf(stderr, "FAIL: %s: fault=%d done=%d fault_code=%d, expected fault=1 done=0 "
                         "fault_code=1 (FAULT_ILLEGAL_OP)\n",
                         nm, int(s.dut->fault), int(s.dut->done), int(s.dut->fault_code));
            ++tests_fail;
            ++tests_run;
        }
    }
}

// ============================================================================
// Test: all 8 gen-2 ops are implemented (P2-P5) for flags=1 (FP16 storage),
// but flags=0 (FP32/W8A32 storage) is permanently out of scope and must
// fault FAULT_UNSUPPORTED_OP. Permanent invariant (no longer per-phase).
// ============================================================================
static void test_gen2_unsupported() {
    const char* name = "gen2_flags0_unsupported_fault";
    SimHarness s;
    // 0x19 VADD_FP32 with flags=0 (FP32 storage) — legal opcode, supported
    // path is flags=1 only; flags=0 -> FAULT_UNSUPPORTED_OP at dispatch.
    s.load({ insn::R_TYPE(0x19, 0, 0, 0, 0, 0, 0, 0, 0), insn::HALT() });
    s.run(500);
    EXPECT(s.dut->fault == 1, "fault asserted for gen-2 flags=0");
    EXPECT(s.dut->done  == 0, "done should be 0 on fault");
    EXPECT(s.dut->fault_code == 6, "fault_code = FAULT_UNSUPPORTED_OP (6)");
    TEST_PASS(name);
}

// ============================================================================
// Test: CONFIG_ATTN validates and persists attention context
// ============================================================================
static void test_config_attn_context() {
    const char* name = "config_attn_context_registers";
    SimHarness s;
    s.load({
        insn::CONFIG_TILE(1, 1, 1),
        insn::CONFIG_ATTN(3, 16, 0b11),
        insn::HALT(),
    });
    s.run(1000);
    EXPECT(s.dut->done == 1, "done after CONFIG_ATTN + HALT");
    EXPECT(s.dut->fault == 0, "CONFIG_ATTN should not fault");
    EXPECT(s.dut->rootp->taccel_top__DOT__attn_valid == 1,
           "attention context should be valid");
    EXPECT(s.dut->rootp->taccel_top__DOT__attn_query_row_base == 3,
           "query_row_base mismatch");
    EXPECT(s.dut->rootp->taccel_top__DOT__attn_valid_kv_len == 16,
           "valid_kv_len mismatch");
    EXPECT(s.dut->rootp->taccel_top__DOT__attn_mode == 0b11,
           "attention mode mismatch");
    TEST_PASS(name);
}

// ============================================================================
// Test: CONFIG_ATTN and masked ops report configuration faults
// ============================================================================
static void test_config_attn_faults() {
    expect_fault_program("config_attn_without_config_tile",
                         { insn::CONFIG_ATTN(0, 16, 0b01) }, 4, 1000);
    expect_fault_program("config_attn_mode_zero",
                         { insn::CONFIG_TILE(1, 1, 1),
                           insn::CONFIG_ATTN(0, 16, 0b00) }, 4, 1000);
    expect_fault_program("config_attn_valid_kv_zero",
                         { insn::CONFIG_TILE(1, 1, 1),
                           insn::CONFIG_ATTN(0, 0, 0b01) }, 4, 1000);
    expect_fault_program("config_attn_reserved_bits",
                         { insn::CONFIG_TILE(1, 1, 1),
                           insn::CONFIG_ATTN(0, 16, 0b01) | 1ULL }, 1, 1000);
}

// CONFIG_ATTN context validation, exercised on the LIVE gen-2 masked op.
//
// 2026-07-17: these cases used the gen-1 MASKED_SOFTMAX (0x15) /
// MASKED_SOFTMAX_ATTNV (0x16), which commit e7b3314 (2026-05-23) STRIPPED from
// silicon — decode now traps them as FAULT_ILLEGAL_OP (1), so they faulted for
// the wrong reason and could no longer reach the CONFIG_ATTN check at all. The
// only masked op left in the design is gen-2 OP_MASKED_SOFTMAX_FP32 (0x1D), so
// the cases are re-pointed at it via the generic R_TYPE builder (flags=1 is
// required: control_unit raises FAULT_UNSUPPORTED_OP when fp_flags==0).
//
// The expected code stays FAULT_NO_CONFIG (4): control_unit.sv fires it for
// `is_masked_sfu_op_w && !masked_attn_valid_now`, and is_masked_sfu_op_w
// includes 0x1D. CONFIG_TILE(1,1,1) encodes tile_n=0, so the op's key columns
// = (tile_n+1)<<4 = 16 — which is what makes 32 a genuine mismatch below.
static uint64_t MASKED_SOFTMAX_FP32(int src1_buf, int src1_off, int dst_buf, int dst_off,
                                    int sreg) {
    return insn::R_TYPE(0x1D, src1_buf, src1_off, /*src2_buf=*/0, /*src2_off=*/0,
                        dst_buf, dst_off, sreg, /*flags=*/1);
}

static void test_masked_sfu_context_faults() {
    // No CONFIG_ATTN at all -> attn_valid=0 -> masked_attn_valid_now=0.
    expect_fault_program("masked_softmax_fp32_without_config_attn",
                         { insn::CONFIG_TILE(1, 1, 1),
                           MASKED_SOFTMAX_FP32(2, 0, 0, 0, 0) }, 4, 1000);
    // Padded mode requires key_cols >= valid_kv_len: 16 >= 32 is false.
    expect_fault_program("masked_softmax_fp32_padded_len_exceeds_tile",
                         { insn::CONFIG_TILE(1, 1, 1),
                           insn::CONFIG_ATTN(0, 32, 0b01),
                           MASKED_SOFTMAX_FP32(2, 0, 0, 0, 0) }, 4, 1000);
    // Pure-causal mode requires key_cols == valid_kv_len: 16 != 32.
    expect_fault_program("masked_softmax_fp32_pure_causal_len_mismatch",
                         { insn::CONFIG_TILE(1, 1, 1),
                           insn::CONFIG_ATTN(0, 32, 0b10),
                           MASKED_SOFTMAX_FP32(2, 0, 0, 0, 0) }, 4, 1000);
}

// ============================================================================
// Test: Stage E helper/SFU paths are now legal and complete cleanly
// ============================================================================
static void test_stage_e_paths() {
    struct StageECase {
        const char* name;
        std::vector<uint64_t> prog;
    };
    const StageECase cases[] = {
        { "requant_pc_dispatch", {
            insn::CONFIG_TILE(1, 1, 1),
            insn::REQUANT_PC(2, 0, 1, 0, 0, 0, 0),
            insn::HALT()
        }},
        { "scale_mul_dispatch", {
            insn::CONFIG_TILE(1, 1, 1),
            insn::SET_SCALE(2, 0x3800),
            insn::SCALE_MUL(0, 0, 1, 0, 2),
            insn::HALT()
        }},
        { "dequant_add_dispatch", {
            insn::CONFIG_TILE(1, 1, 1),
            insn::SET_SCALE(4, 0x2C00),
            insn::SET_SCALE(5, 0x3400),
            insn::DEQUANT_ADD(2, 0, 0, 0, 1, 0, 4),
            insn::HALT()
        }},
        // 2026-07-17: the softmax_attnv (0x12) / masked_softmax (0x15) /
        // masked_softmax_attnv (0x16) dispatch cases were RETIRED here. All
        // three opcodes were stripped from silicon by e7b3314 and now fault
        // FAULT_ILLEGAL_OP at decode, so they asserted "halts cleanly" against
        // ops that cannot execute. Gen-2 masked-softmax dispatch through
        // SYNC(0b100) is covered by test_sfu.cpp against real vectors (it
        // drives 0x1D with CONFIG_ATTN and real SRAM contents); duplicating it
        // here with zero-filled SRAM would add no coverage.
    };

    for (const auto& tc : cases) {
        SimHarness s;
        s.load(tc.prog);
        s.run(100000);
        EXPECT(s.dut->done == 1, "stage E path should halt cleanly");
        EXPECT(s.dut->fault == 0, "stage E path should not fault");
        TEST_PASS(tc.name);
    }
}

// ============================================================================
// Test: Stage D SFU ops require CONFIG_TILE
// ============================================================================
// A compute op without CONFIG_TILE must raise FAULT_NO_CONFIG (4).
//
// 2026-07-17: re-pointed from the gen-1 SOFTMAX (0x0E) / LAYERNORM (0x0F) /
// GELU (0x10) — stripped by e7b3314, so they now trap as FAULT_ILLEGAL_OP (1)
// at decode and never reach the tile_valid check — onto their live gen-2
// counterparts. control_unit.sv lists OP_LAYERNORM_FP32 / OP_GELU_FP32 /
// OP_MASKED_SOFTMAX_FP32 in the same `if (!tile_valid) -> FAULT_NO_CONFIG` arm,
// so this asserts exactly the property the gen-1 cases used to.
static void test_sfu_no_config_faults() {
    expect_fault_program("layernorm_fp32_without_config_tile",
                         { insn::R_TYPE(0x1A, 0, 0, 0, 0, 1, 0, 0, /*flags=*/1) },
                         4, 1000);
    expect_fault_program("gelu_fp32_without_config_tile",
                         { insn::R_TYPE(0x1B, 0, 0, 0, 0, 0, 0, 0, /*flags=*/1) },
                         4, 1000);
    expect_fault_program("masked_softmax_fp32_without_config_tile",
                         { MASKED_SOFTMAX_FP32(2, 0, 0, 0, 0) }, 4, 1000);
}

// ============================================================================
// RETIRED 2026-07-17: test_sfu_dispatch_paths.
//
// All three of its cases dispatched gen-1 SOFTMAX (0x0E) / LAYERNORM (0x0F) /
// GELU (0x10) and asserted "halts cleanly". Commit e7b3314 (2026-05-23)
// stripped those opcodes from silicon — decode_unit now traps them as
// FAULT_ILLEGAL_OP — so every case asserted clean completion of an instruction
// the machine is required to reject. The equivalent gen-2 ops (LAYERNORM_FP32
// 0x1A, GELU_FP32 0x1B, MASKED_SOFTMAX_FP32 0x1D) are dispatched through
// SYNC(0b100) against real input vectors by test_sfu.cpp, which is the
// appropriate home for datapath dispatch coverage. Their *control* contract
// (no CONFIG_TILE -> FAULT_NO_CONFIG) is asserted by test_sfu_no_config_faults
// above.
// ============================================================================

// ============================================================================
// Test: SET_SCALE from SRAM is rejected in Phase A
// ============================================================================
static void test_set_scale_from_buffer_unsupported() {
    expect_fault_program("unsupported_set_scale_abuf",
                         { insn::SET_SCALE(0, 7, 1) }, 6, 500);
    expect_fault_program("unsupported_set_scale_wbuf",
                         { insn::SET_SCALE(0, 7, 2) }, 6, 500);
    expect_fault_program("unsupported_set_scale_accum",
                         { insn::SET_SCALE(0, 7, 3) }, 6, 500);
}

// ============================================================================
// Test: multi-burst DMA lengths are supported in Phase B
// ============================================================================
static void test_multiburst_dma_supported() {
    const char* name = "multiburst_dma_supported";
    SimHarness s;
    s.load({
        insn::SET_ADDR_LO(0, 0),
        insn::SET_ADDR_HI(0, 0),
        insn::LOAD(0, 0, 257, 0, 0),
        insn::SYNC(0b001),
        insn::STORE(0, 0, 257, 0, 0),
        insn::SYNC(0b001),
        insn::HALT()
    });
    s.run(20000);
    EXPECT(s.dut->done == 1, "done after multi-burst LOAD/STORE");
    EXPECT(s.dut->fault == 0, "no fault for multi-burst DMA");
    TEST_PASS(name);
}

// ============================================================================
// Test: MATMUL without prior CONFIG_TILE → FAULT_NO_CONFIG
// ============================================================================
static void test_matmul_no_config() {
    const char* name = "matmul_without_config_tile";
    SimHarness s;
    s.load({ insn::MATMUL(0, 0, 1, 0, 2, 0, 0) });
    s.run(500);
    EXPECT(s.dut->fault == 1, "fault for missing CONFIG_TILE");
    EXPECT(s.dut->fault_code == 4, "fault_code = FAULT_NO_CONFIG (4)");
    TEST_PASS(name);
}

// ============================================================================
// Test: fetch RRESP fault is surfaced architecturally
// ============================================================================
static void test_fetch_rresp_fault() {
    const char* name = "fetch_rresp_fault";
    SimHarness s;
    s.load({ insn::NOP(), insn::HALT() });
    s.dram.inject_next_read(/*resp=*/2);
    s.run(500);
    EXPECT(s.dut->fault == 1, "fault asserted for fetch RRESP error");
    EXPECT(s.dut->fault_code == 2, "fault_code = FAULT_DRAM_OOB (2)");
    TEST_PASS(name);
}

// ============================================================================
// Test: single-beat fetch without RLAST faults
// ============================================================================
static void test_fetch_missing_rlast_fault() {
    const char* name = "fetch_missing_rlast_fault";
    SimHarness s;
    s.load({ insn::NOP(), insn::HALT() });
    s.dram.inject_next_read(/*resp=*/0, /*force_last=*/0);
    s.run(500);
    EXPECT(s.dut->fault == 1, "fault asserted for missing fetch RLAST");
    EXPECT(s.dut->fault_code == 2, "fault_code = FAULT_DRAM_OOB (2)");
    TEST_PASS(name);
}

// ============================================================================
// Test: DMA Port A SRAM OOB faults as FAULT_SRAM_OOB
// ============================================================================
static void test_dma_sram_oob_fault() {
    const char* name = "dma_sram_oob_fault";
    SimHarness s;
    s.load({
        insn::SET_ADDR_LO(0, 0),
        insn::SET_ADDR_HI(0, 0),
        insn::LOAD(0/*ABUF*/, 8192, 1, 0, 0),
        insn::SYNC(0b001),
        insn::HALT(),
    });
    s.run(2000);
    EXPECT(s.dut->fault == 1, "fault asserted for DMA SRAM OOB");
    EXPECT(s.dut->fault_code == 3, "fault_code = FAULT_SRAM_OOB (3)");
    TEST_PASS(name);
}

// ============================================================================
// Test: systolic SRAM OOB faults as FAULT_SRAM_OOB
// ============================================================================
static void test_systolic_sram_oob_fault() {
    const char* name = "systolic_sram_oob_fault";
    SimHarness s;
    s.load({
        insn::CONFIG_TILE(1, 1, 1),
        insn::MATMUL(0/*ABUF*/, 8192, 1/*WBUF*/, 0, 2/*ACCUM*/, 0, 0),
        insn::SYNC(0b010),
        insn::HALT(),
    });
    s.run(5000);
    EXPECT(s.dut->fault == 1, "fault asserted for systolic SRAM OOB");
    EXPECT(s.dut->fault_code == 3, "fault_code = FAULT_SRAM_OOB (3)");
    TEST_PASS(name);
}

// ============================================================================
// Test: Long sequence — 10 NOPs + HALT
// ============================================================================
static void test_long_nop_sequence() {
    const char* name = "ten_nops_then_halt";
    SimHarness s;
    std::vector<uint64_t> prog(10, insn::NOP());
    prog.push_back(insn::HALT());
    s.load(prog);
    s.run(10000);
    EXPECT(s.dut->done  == 1, "done after 10 NOPs + HALT");
    EXPECT(s.dut->fault == 0, "no fault");
    TEST_PASS(name);
}

// ============================================================================
// Test: LOAD instruction dispatched (DMA stub → no stall)
// ============================================================================
static void test_load_dispatch() {
    const char* name = "load_dispatch_no_stall";
    SimHarness s;
    s.load({
        insn::SET_ADDR_LO(0, 0),
        insn::SET_ADDR_HI(0, 0),
        insn::LOAD(/*ABUF*/0, /*sram_off*/0, /*xfer_len*/16, /*addr_reg*/0, /*dram_off*/0),
        insn::SYNC(0b001),  // wait for DMA (immediately done, busy=0)
        insn::HALT()
    });
    s.run();
    EXPECT(s.dut->done  == 1, "done after LOAD + SYNC + HALT");
    EXPECT(s.dut->fault == 0, "no fault");
    TEST_PASS(name);
}

// ============================================================================
// Tests added 2026-12-28 with software/tools/mutation_probe.py: each closes a
// hole that a seeded one-line RTL bug went through with every bench green.
// ============================================================================

// SET_ADDR_LO / SET_ADDR_HI "update their respective half without changing the
// other half" (software/docs/isa_spec.md, A-type).  Every program in the suite
// wrote LO first and HI second (or rewrote HI afterwards), so a SET_ADDR_LO
// that cleared bits [55:28] was invisible.  Both orders are checked here, on
// all four registers, with complementary bit patterns.
static uint64_t addr_reg_peek(const SimHarness& s, int reg) {
    return uint64_t(s.dut->rootp->taccel_top__DOT__u_regfile__DOT__addr_regs[reg])
           & 0x00FFFFFFFFFFFFFFULL;
}

static void test_set_addr_halves_independent() {
    const char* name = "set_addr_halves_independent";
    constexpr uint32_t M28 = 0x0FFFFFFF;
    {
        // HI first, then LO: the high half must survive the LO write.
        static const uint32_t hi[4] = {0x0FFFFFFF, 0x0A5A5A5A, 0x00000001, 0x08000000};
        static const uint32_t lo[4] = {0x00000000, 0x05A5A5A5, 0x08000000, 0x00000001};
        SimHarness s;
        std::vector<uint64_t> prog;
        for (int r = 0; r < 4; r++) {
            prog.push_back(insn::SET_ADDR_HI(r, hi[r]));
            prog.push_back(insn::SET_ADDR_LO(r, lo[r]));
        }
        prog.push_back(insn::HALT());
        s.load(prog);
        s.run(2000);
        EXPECT(s.dut->done == 1 && s.dut->fault == 0, "HI-then-LO program should halt cleanly");
        for (int r = 0; r < 4; r++) {
            const uint64_t expected = (uint64_t(hi[r]) << 28) | uint64_t(lo[r]);
            if (addr_reg_peek(s, r) != expected)
                fprintf(stderr, "  R%d = 0x%014llx, expected 0x%014llx\n", r,
                        (unsigned long long)addr_reg_peek(s, r), (unsigned long long)expected);
            EXPECT(addr_reg_peek(s, r) == expected,
                   "SET_ADDR_HI then SET_ADDR_LO: 56-bit composition mismatch");
        }
    }
    {
        // Rewriting one half later leaves the other half, and the other
        // registers, alone.
        SimHarness s;
        s.load({
            insn::SET_ADDR_LO(0, 0x0123456), insn::SET_ADDR_HI(0, 0x0ABCDEF),
            insn::SET_ADDR_LO(0, 0x0FEDCBA),                 // R0 = ABCDEF : FEDCBA
            insn::SET_ADDR_HI(1, 0x0111111), insn::SET_ADDR_LO(1, 0x0222222),
            insn::SET_ADDR_HI(1, 0x0333333),                 // R1 = 333333 : 222222
            insn::SET_ADDR_HI(2, M28),                       // R2 = FFFFFFF : 0
            insn::SET_ADDR_LO(3, M28),                       // R3 = 0 : FFFFFFF
            insn::HALT()
        });
        s.run(2000);
        EXPECT(s.dut->done == 1 && s.dut->fault == 0, "half-rewrite program should halt cleanly");
        EXPECT(addr_reg_peek(s, 0) == ((uint64_t(0x0ABCDEF) << 28) | 0x0FEDCBA),
               "second SET_ADDR_LO must keep R0[55:28]");
        EXPECT(addr_reg_peek(s, 1) == ((uint64_t(0x0333333) << 28) | 0x0222222),
               "second SET_ADDR_HI must keep R1[27:0]");
        EXPECT(addr_reg_peek(s, 2) == (uint64_t(M28) << 28), "SET_ADDR_HI alone must leave R2[27:0] = 0");
        EXPECT(addr_reg_peek(s, 3) == uint64_t(M28), "SET_ADDR_LO alone must leave R3[55:28] = 0");
    }
    TEST_PASS(name);
}

// Buffer ID 0b11 is reserved: FAULT_BAD_BUF (5) for every instruction format
// that names a buffer.  Before this test the suite checked the reserved ID
// only at decode level and only for LOAD / BUF_COPY.src / three R-type ops, so
// a STORE to buffer 3 reaching the DMA (which reports FAULT_SRAM_OOB instead)
// went unnoticed.
static void test_reserved_buffer_id_faults() {
    constexpr uint32_t BAD_BUF = 5;
    expect_fault_program("bad_buf_load",
                         { insn::LOAD(3, 0, 1, 0, 0), insn::SYNC(0b001), insn::HALT() },
                         BAD_BUF, 2000);
    expect_fault_program("bad_buf_store",
                         { insn::STORE(3, 0, 1, 0, 0), insn::SYNC(0b001), insn::HALT() },
                         BAD_BUF, 2000);
    expect_fault_program("bad_buf_buf_copy_src",
                         { insn::BUF_COPY(3, 0, 0, 0, 1, 0), insn::HALT() }, BAD_BUF, 2000);
    expect_fault_program("bad_buf_buf_copy_dst",
                         { insn::BUF_COPY(0, 0, 3, 0, 1, 0), insn::HALT() }, BAD_BUF, 2000);
    expect_fault_program("bad_buf_matmul_src1",
                         { insn::CONFIG_TILE(1, 1, 1),
                           insn::MATMUL(3, 0, 1, 0, 2, 0, 0), insn::SYNC(0b010), insn::HALT() },
                         BAD_BUF, 5000);
    expect_fault_program("bad_buf_matmul_src2",
                         { insn::CONFIG_TILE(1, 1, 1),
                           insn::MATMUL(0, 0, 3, 0, 2, 0, 0), insn::SYNC(0b010), insn::HALT() },
                         BAD_BUF, 5000);
    expect_fault_program("bad_buf_matmul_dst",
                         { insn::CONFIG_TILE(1, 1, 1),
                           insn::MATMUL(0, 0, 1, 0, 3, 0, 0), insn::SYNC(0b010), insn::HALT() },
                         BAD_BUF, 5000);
    expect_fault_program("bad_buf_gen2_vadd_fp32_dst",
                         { insn::CONFIG_TILE(1, 1, 1),
                           insn::R_TYPE(0x19, 0, 0, 0, 16, 3, 0, 0, /*flags=*/1),
                           insn::SYNC(0b100), insn::HALT() },
                         BAD_BUF, 5000);
}

// CONFIG_ATTN reserved bits [32:0] must be zero -> FAULT_ILLEGAL_OP (1).  The
// existing case sets bit 0 only; a reserved mask that stopped at bit 31 passed.
// Both ends of the field and its interior are checked on an otherwise valid
// word, which must itself be accepted.
static void test_config_attn_reserved_field_faults() {
    constexpr uint32_t ILLEGAL_OP = 1;
    const uint64_t valid = insn::CONFIG_ATTN(0, 16, 0b01);
    static const int bits[] = {32, 31, 16, 1};
    char nm[48];
    for (int bit : bits) {
        std::snprintf(nm, sizeof(nm), "config_attn_reserved_bit_%d", bit);
        expect_fault_program(nm, { insn::CONFIG_TILE(1, 1, 1), valid | (1ULL << bit), insn::HALT() },
                             ILLEGAL_OP, 1000);
    }
    const char* name = "config_attn_reserved_zero_accepted";
    SimHarness s;
    s.load({ insn::CONFIG_TILE(1, 1, 1), valid, insn::HALT() });
    s.run(1000);
    EXPECT(s.dut->done == 1 && s.dut->fault == 0, "CONFIG_ATTN with reserved bits zero must not fault");
    TEST_PASS(name);
}

// SYNC(SFU) is an ordering point: it retires only when the SFU is idle, so
// nothing after it can take effect before the SFU operation issued before it.
//
// Every SFU bench runs "op; SYNC(0b100); HALT" or follows the SYNC with another
// dispatch.  HALT is a full barrier and every dispatch arm waits on sfu_busy by
// itself, so a SYNC whose wait ignored sfu_busy changed nothing those benches
// could see (mutation `sync_sfu` survived test_sfu on 2026-12-28).  The
// instructions that do NOT wait for the engines are the ones that expose it;
// SET_SCALE is the one that shares state with the SFU: MAX_ABS_REDUCE (0x1F)
// writes scale_regs[sreg] and [sreg+1] when it finishes.
//
//   0x1F(sreg=5) ; SYNC(mask) ; SET_SCALE(5,a) ; SET_SCALE(6,b) ; HALT
//
// The golden model runs these in program order, so the SET_SCALE values are
// final.  Without the wait the SET_SCALEs land first and the SFU overwrites
// them.  Checked twice: on the scale registers, and directly on the retire
// stream (no SYNC retire while sfu_busy is high).
static void test_sync_waits_for_sfu() {
    constexpr uint16_t SFU5 = 0x4FF0;    // np.float16(127 / 4.0) = 31.75
    constexpr uint16_t SFU6 = 0x2808;    // np.float16(4.0 / 127)
    constexpr uint16_t LATE5 = 0x3C00;   // 1.0
    constexpr uint16_t LATE6 = 0x4000;   // 2.0
    const uint32_t op_sync = uint32_t((insn::SYNC(0b100) >> insn::OPCODE_SHIFT) & 0x1F);

    // One 16x16 FP16 tile (ABUF rows 0..31): all 1.0 except one -4.0, so the
    // golden model's max_abs is 4.0.
    std::vector<uint8_t> tile(16 * 16 * 2);
    for (size_t i = 0; i < tile.size(); i += 2) { tile[i] = 0x00; tile[i + 1] = 0x3C; }
    tile[2 * 37 + 1] = 0xC4;
    const uint64_t max_abs_op = insn::R_TYPE(0x1F, tbutil::BUF_ABUF_ID, 0, tbutil::BUF_ABUF_ID, 0, tbutil::BUF_ABUF_ID, 0, 5, 1);

    {
        // Control: with nothing after the SYNC the SFU's own result is final.
        // This is what makes the ordering run below able to tell the orders apart.
        const char* name = "sync_sfu_control_max_abs_result";
        SimHarness s;
        tbutil::sram_write_bytes(s.dut.get(), tbutil::BUF_ABUF_ID, 0, tile);
        s.load({ insn::CONFIG_TILE(1, 1, 1), max_abs_op, insn::SYNC(0b100), insn::HALT() });
        s.run(200000);
        EXPECT(s.dut->done == 1 && s.dut->fault == 0, "control program must halt cleanly");
        const uint32_t g5 = s.dut->rootp->taccel_top__DOT__u_regfile__DOT__scale_regs[5];
        const uint32_t g6 = s.dut->rootp->taccel_top__DOT__u_regfile__DOT__scale_regs[6];
        if (g5 != SFU5 || g6 != SFU6)
            std::printf("  scale5=%04x (expected %04x) scale6=%04x (expected %04x)\n", g5, SFU5, g6, SFU6);
        EXPECT(g5 == SFU5 && g6 == SFU6, "0x1F must write 127/max_abs and max_abs/127");
        TEST_PASS(name);
    }

    static const int masks[] = {0b100, 0b111};
    char nm[48];
    for (int mask : masks) {
        std::snprintf(nm, sizeof(nm), "sync_waits_for_sfu_mask_%d", mask);
        const char* name = nm;
        SimHarness s;
        tbutil::sram_write_bytes(s.dut.get(), tbutil::BUF_ABUF_ID, 0, tile);
        s.load({
            insn::CONFIG_TILE(1, 1, 1),
            max_abs_op,
            insn::SYNC(uint8_t(mask)),
            insn::SET_SCALE(5, LATE5),
            insn::SET_SCALE(6, LATE6),
            insn::HALT(),
        });
        s.start();
        bool sfu_ran = false;
        int sync_retires = 0;
        int early_retires = 0;
        for (int cycle = 0; cycle < 200000 && !s.dut->done && !s.dut->fault; ++cycle) {
            s.step();
            const auto* r = s.dut->rootp;
            if (r->taccel_top__DOT__sfu_busy) sfu_ran = true;
            if (r->taccel_top__DOT__obs_retire_pulse_w &&
                r->taccel_top__DOT__obs_retire_opcode_w == op_sync) {
                ++sync_retires;
                if (r->taccel_top__DOT__sfu_busy || !sfu_ran) ++early_retires;
            }
        }
        const auto* r = s.dut->rootp;
        const uint32_t g5 = r->taccel_top__DOT__u_regfile__DOT__scale_regs[5];
        const uint32_t g6 = r->taccel_top__DOT__u_regfile__DOT__scale_regs[6];
        if (g5 != LATE5 || g6 != LATE6)
            std::printf("  %s: scale5=%04x (expected %04x) scale6=%04x (expected %04x)\n",
                        name, g5, LATE5, g6, LATE6);
        if (early_retires != 0)
            std::printf("  %s: %d SYNC retire(s) with sfu_busy high or before the SFU started\n",
                        name, early_retires);
        EXPECT(s.dut->done == 1 && s.dut->fault == 0, "program must halt cleanly");
        EXPECT(sfu_ran, "the SFU never ran: the test checks nothing");
        EXPECT(sync_retires == 1, "exactly one SYNC must retire");
        EXPECT(r->taccel_top__DOT__obs_sync_wait_sfu_cycles_q > 0,
               "SYNC found the SFU idle: the test checks nothing");
        EXPECT(g5 == LATE5 && g6 == LATE6,
               "SET_SCALE after SYNC(SFU) must be the last writer of the scale registers");
        EXPECT(early_retires == 0, "SYNC(SFU) retired while the SFU was still running");
        TEST_PASS(name);
    }
}

// ============================================================================
// main
// ============================================================================
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);

    test_nop_halt();
    test_multi_nop_halt();
    test_immediate_halt();
    test_config_tile();
    test_config_tile_then_matmul();
    test_set_scale();
    test_set_addr();
    test_sync_nop();
    test_sync_all_idle();
    test_illegal_opcode();
    test_retired_opcode_fault_code();
    test_gen2_unsupported();
    test_config_attn_context();
    test_config_attn_faults();
    test_masked_sfu_context_faults();
    test_stage_e_paths();
    test_sfu_no_config_faults();
    test_set_scale_from_buffer_unsupported();
    test_multiburst_dma_supported();
    test_matmul_no_config();
    test_fetch_rresp_fault();
    test_fetch_missing_rlast_fault();
    test_dma_sram_oob_fault();
    test_systolic_sram_oob_fault();
    test_long_nop_sequence();
    test_load_dispatch();
    test_set_addr_halves_independent();
    test_reserved_buffer_id_faults();
    test_config_attn_reserved_field_faults();
    test_sync_waits_for_sfu();

    printf("\n%d / %d tests passed\n", tests_pass, tests_run);
    if (tests_pass != tests_run) std::exit(1);
    return 0;
}
