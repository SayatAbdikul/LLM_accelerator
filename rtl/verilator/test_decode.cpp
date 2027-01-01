// Verilator unit tests for decode_unit via tb_decode_unit wrapper.
//
// Tests that every instruction format is decoded correctly — all field
// positions must match software/taccel/isa/encoding.py exactly.
//
// Purely combinational: no clock required.

#include "Vtb_decode_unit.h"
#include "verilated.h"
#include "tb_coverage.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <memory>

// ============================================================================
// Bit-position constants (mirror software/taccel/isa/opcodes.py)
// ============================================================================
static const int OPCODE_SHIFT      = 59;
static const int R_SRC1_BUF_SHIFT  = 57;
static const int R_SRC1_OFF_SHIFT  = 41;
static const int R_SRC2_BUF_SHIFT  = 39;
static const int R_SRC2_OFF_SHIFT  = 23;
static const int R_DST_BUF_SHIFT   = 21;
static const int R_DST_OFF_SHIFT   = 5;
static const int R_SREG_SHIFT      = 1;
static const int R_FLAGS_SHIFT     = 0;
static const int M_BUF_ID_SHIFT    = 57;
static const int M_SRAM_OFF_SHIFT  = 41;
static const int M_XFER_LEN_SHIFT  = 25;
static const int M_ADDR_REG_SHIFT  = 23;
static const int M_DRAM_OFF_SHIFT  = 7;
static const int B_SRC_BUF_SHIFT   = 57;
static const int B_SRC_OFF_SHIFT   = 41;
static const int B_DST_BUF_SHIFT   = 39;
static const int B_DST_OFF_SHIFT   = 23;
static const int B_LENGTH_SHIFT    = 7;
static const int B_SRC_ROWS_SHIFT  = 1;
static const int B_TRANSPOSE_SHIFT = 0;
static const int A_ADDR_REG_SHIFT  = 57;
static const int A_IMM28_SHIFT     = 29;
static const int C_M_SHIFT         = 49;
static const int C_N_SHIFT         = 39;
static const int C_K_SHIFT         = 29;
static const int ATTN_QUERY_ROW_BASE_SHIFT = 47;
static const int ATTN_VALID_KV_LEN_SHIFT   = 35;
static const int ATTN_MODE_SHIFT           = 33;
static const int SS_SREG_SHIFT     = 55;
static const int SS_SRC_MODE_SHIFT = 53;
static const int SS_IMM16_SHIFT    = 37;
static const int SYNC_MASK_SHIFT   = 56;

// Apply instruction word and re-evaluate combinational logic
static Vtb_decode_unit* g_dut = nullptr;
static std::string g_test;
static int tests_run = 0, tests_pass = 0;

static void apply(uint64_t word) {
    g_dut->insn_data = word;
    g_dut->eval();
}

static void check_impl(const char* field, uint64_t got, uint64_t exp,
                        const char* file, int line) {
    if (got != exp) {
        fprintf(stderr, "FAIL [%s] field '%s': got 0x%llx, expected 0x%llx  (%s:%d)\n",
                g_test.c_str(), field,
                (unsigned long long)got, (unsigned long long)exp, file, line);
        std::exit(1);
    }
}
#define CHK(field, expected) check_impl(#field, (uint64_t)(g_dut->field), \
                                         (uint64_t)(expected), __FILE__, __LINE__)

static void begin_test(const char* name) {
    g_test = name;
    tests_run++;
}
static void end_test() {
    printf("PASS: %s\n", g_test.c_str());
    tests_pass++;
}

// ============================================================================
// Reserved-encoding matrix (2026-12-28, added with software/tools/mutation_probe.py).
//
// The directed cases in main() check ONE opcode per format and ONE reserved
// bit: LOAD for the M-type buffer check, src_buf for BUF_COPY, bit 0 for
// CONFIG_ATTN.  Two seeded decode bugs therefore passed every case: STORE
// dropped from the M-type reserved-buffer check, and the CONFIG_ATTN reserved
// mask shortened from [32:0] to [31:0].  This walks the contract of
// software/docs/isa_spec.md field by field instead:
//   - buffer ID 0b11 is illegal in EVERY buffer field of EVERY opcode that has
//     one (R-, M- and B-type); IDs 0..2 are legal there;
//   - the same bit positions hold ordinary data in the S/A/C/ATTN formats and
//     must not be mistaken for a buffer ID;
//   - CONFIG_ATTN: each reserved bit [32:0] alone makes the word illegal, each
//     defined bit [58:33] alone does not;
//   - the reserved bits the spec documents as ignored (M-type [2:1], C-type
//     [15:0]) stay ignored.
// ============================================================================
static int g_matrix_checks = 0;

static void expect_illegal(const char* what, uint64_t word, uint64_t expected) {
    char nm[160];
    std::snprintf(nm, sizeof(nm), "decode_reserved_matrix: %s, word 0x%016llx",
                  what, (unsigned long long)word);
    g_test = nm;
    apply(word);
    CHK(opcode,  word >> OPCODE_SHIFT);
    CHK(illegal, expected);
    g_matrix_checks++;
}

static void run_reserved_encoding_matrix() {
    char what[96];

    // -- R-type: src1_buf [58:57], src2_buf [40:39], dst_buf [22:21] ---------
    static const uint64_t kRType[] = {0x0A, 0x0B, 0x0C, 0x0D, 0x11, 0x13,
                                      0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1D, 0x1E, 0x1F};
    static const int kRShift[3] = {R_SRC1_BUF_SHIFT, R_SRC2_BUF_SHIFT, R_DST_BUF_SHIFT};
    static const char* const kRField[3] = {"src1_buf", "src2_buf", "dst_buf"};
    begin_test("decode_reserved_matrix_r_type_buffers");
    for (uint64_t op : kRType) {
        for (int f = 0; f < 3; f++) {
            for (uint64_t id = 0; id < 4; id++) {
                // The two other buffer fields hold the two other LEGAL IDs.
                uint64_t word = op << OPCODE_SHIFT;
                for (int g = 0; g < 3; g++)
                    word |= (g == f ? id : uint64_t((f + g) % 3)) << kRShift[g];
                std::snprintf(what, sizeof(what), "opcode 0x%02llx %s=%llu",
                              (unsigned long long)op, kRField[f], (unsigned long long)id);
                expect_illegal(what, word, id == 3);
            }
        }
    }
    g_test = "decode_reserved_matrix_r_type_buffers";
    end_test();

    // -- M-type (LOAD 0x07, STORE 0x08): buf_id [58:57] ----------------------
    begin_test("decode_reserved_matrix_m_type_buffers");
    static const uint64_t kMType[] = {0x07, 0x08};
    for (uint64_t op : kMType) {
        for (uint64_t id = 0; id < 4; id++) {
            std::snprintf(what, sizeof(what), "opcode 0x%02llx buf_id=%llu",
                          (unsigned long long)op, (unsigned long long)id);
            expect_illegal(what, (op << OPCODE_SHIFT) | (id << M_BUF_ID_SHIFT) |
                                 (uint64_t(1) << M_XFER_LEN_SHIFT), id == 3);
        }
        // Bits [2:1] are documented as ignored by both decoders.
        std::snprintf(what, sizeof(what), "opcode 0x%02llx ignored bits [2:1]",
                      (unsigned long long)op);
        expect_illegal(what, (op << OPCODE_SHIFT) | uint64_t(0x6), 0);
    }
    g_test = "decode_reserved_matrix_m_type_buffers";
    end_test();

    // -- B-type (BUF_COPY 0x09): src_buf [58:57], dst_buf [40:39] ------------
    begin_test("decode_reserved_matrix_b_type_buffers");
    for (uint64_t id = 0; id < 4; id++) {
        std::snprintf(what, sizeof(what), "opcode 0x09 src_buf=%llu", (unsigned long long)id);
        expect_illegal(what, (uint64_t(0x09) << OPCODE_SHIFT) | (id << B_SRC_BUF_SHIFT) |
                             (uint64_t(1) << B_DST_BUF_SHIFT), id == 3);
        std::snprintf(what, sizeof(what), "opcode 0x09 dst_buf=%llu", (unsigned long long)id);
        expect_illegal(what, (uint64_t(0x09) << OPCODE_SHIFT) | (uint64_t(2) << B_SRC_BUF_SHIFT) |
                             (id << B_DST_BUF_SHIFT), id == 3);
    }
    g_test = "decode_reserved_matrix_b_type_buffers";
    end_test();

    // -- Formats without a buffer field: 0b11 at [58:57] / [40:39] is data ----
    begin_test("decode_reserved_matrix_no_buffer_formats");
    expect_illegal("SYNC mask=0b111",
                   (uint64_t(0x02) << OPCODE_SHIFT) | (uint64_t(7) << SYNC_MASK_SHIFT), 0);
    expect_illegal("CONFIG_TILE M=1024 N=1024 K=1024",
                   (uint64_t(0x03) << OPCODE_SHIFT) | (uint64_t(0x3FF) << C_M_SHIFT) |
                   (uint64_t(0x3FF) << C_N_SHIFT) | (uint64_t(0x3FF) << C_K_SHIFT), 0);
    expect_illegal("CONFIG_TILE ignored bits [15:0]",
                   (uint64_t(0x03) << OPCODE_SHIFT) | uint64_t(0xFFFF), 0);
    expect_illegal("SET_SCALE S15 imm=0xFFFF",
                   (uint64_t(0x04) << OPCODE_SHIFT) | (uint64_t(15) << SS_SREG_SHIFT) |
                   (uint64_t(0xFFFF) << SS_IMM16_SHIFT), 0);
    expect_illegal("SET_ADDR_LO R3 imm=0xFFFFFFF",
                   (uint64_t(0x05) << OPCODE_SHIFT) | (uint64_t(3) << A_ADDR_REG_SHIFT) |
                   (uint64_t(0xFFFFFFF) << A_IMM28_SHIFT), 0);
    expect_illegal("SET_ADDR_HI R3 imm=0xFFFFFFF",
                   (uint64_t(0x06) << OPCODE_SHIFT) | (uint64_t(3) << A_ADDR_REG_SHIFT) |
                   (uint64_t(0xFFFFFFF) << A_IMM28_SHIFT), 0);
    g_test = "decode_reserved_matrix_no_buffer_formats";
    end_test();

    // -- CONFIG_ATTN: reserved [32:0] must be zero, [58:33] are fields --------
    begin_test("decode_reserved_matrix_config_attn_bits");
    const uint64_t attn = (uint64_t(0x14) << OPCODE_SHIFT) |
                          (uint64_t(19)   << ATTN_QUERY_ROW_BASE_SHIFT) |
                          (uint64_t(48)   << ATTN_VALID_KV_LEN_SHIFT) |
                          (uint64_t(0b11) << ATTN_MODE_SHIFT);
    for (int bit = 0; bit <= 32; bit++) {
        std::snprintf(what, sizeof(what), "CONFIG_ATTN reserved bit %d set", bit);
        expect_illegal(what, attn | (uint64_t(1) << bit), 1);
    }
    for (int bit = 33; bit <= 58; bit++) {
        std::snprintf(what, sizeof(what), "CONFIG_ATTN field bit %d set", bit);
        expect_illegal(what, (uint64_t(0x14) << OPCODE_SHIFT) | (uint64_t(1) << bit), 0);
    }
    expect_illegal("CONFIG_ATTN all field bits set, reserved zero",
                   (uint64_t(0x14) << OPCODE_SHIFT) | (((uint64_t(1) << 26) - 1) << 33), 0);
    g_test = "decode_reserved_matrix_config_attn_bits";
    end_test();

    // The loops above must really have run: 14*3*4 R-type, 2*5 M-type,
    // 4*2 B-type, 6 no-buffer, 33 + 26 + 1 CONFIG_ATTN.
    begin_test("decode_reserved_matrix_check_count");
    check_impl("g_matrix_checks", uint64_t(g_matrix_checks), 168 + 10 + 8 + 6 + 60,
               __FILE__, __LINE__);
    end_test();
}

// ============================================================================
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    g_dut = new Vtb_decode_unit;
    tbcov::model_created();

    // -----------------------------------------------------------------------
    // NOP
    // -----------------------------------------------------------------------
    begin_test("decode_nop");
    apply(uint64_t(0x00) << OPCODE_SHIFT);
    CHK(opcode,  0x00);
    CHK(illegal, 0);
    end_test();

    // -----------------------------------------------------------------------
    // HALT
    // -----------------------------------------------------------------------
    begin_test("decode_halt");
    apply(uint64_t(0x01) << OPCODE_SHIFT);
    CHK(opcode,  0x01);
    CHK(illegal, 0);
    end_test();

    // -----------------------------------------------------------------------
    // SYNC resource_mask = 0b101
    // -----------------------------------------------------------------------
    begin_test("decode_sync_mask_101");
    apply((uint64_t(0x02) << OPCODE_SHIFT) | (uint64_t(0b101) << SYNC_MASK_SHIFT));
    CHK(opcode,    0x02);
    CHK(illegal,   0);
    CHK(sync_mask, 0b101);
    end_test();

    // -----------------------------------------------------------------------
    // CONFIG_TILE M=3, N=5, K=12  (stored 0-based)
    // -----------------------------------------------------------------------
    begin_test("decode_config_tile_3_5_12");
    apply((uint64_t(0x03) << OPCODE_SHIFT) |
          (uint64_t(2)    << C_M_SHIFT)    |   // M=3 encoded as 2
          (uint64_t(4)    << C_N_SHIFT)    |   // N=5 encoded as 4
          (uint64_t(11)   << C_K_SHIFT));       // K=12 encoded as 11
    CHK(opcode,   0x03);
    CHK(illegal,  0);
    CHK(c_tile_m, 2);
    CHK(c_tile_n, 4);
    CHK(c_tile_k, 11);
    end_test();

    // -----------------------------------------------------------------------
    // SET_SCALE S5, imm=0x3C00 (1.0 FP16)
    // -----------------------------------------------------------------------
    begin_test("decode_set_scale_s5_1_0");
    apply((uint64_t(0x04)   << OPCODE_SHIFT)      |
          (uint64_t(5)       << SS_SREG_SHIFT)     |
          (uint64_t(0)       << SS_SRC_MODE_SHIFT) |
          (uint64_t(0x3C00)  << SS_IMM16_SHIFT));
    CHK(opcode,    0x04);
    CHK(illegal,   0);
    CHK(s_sreg,    5);
    CHK(s_src_mode,0);
    CHK(s_imm16,   0x3C00);
    end_test();

    // -----------------------------------------------------------------------
    // SET_SCALE S0, src_mode=2 (from WBUF), offset=7
    // -----------------------------------------------------------------------
    begin_test("decode_set_scale_from_wbuf");
    apply((uint64_t(0x04) << OPCODE_SHIFT)      |
          (uint64_t(0)    << SS_SREG_SHIFT)     |
          (uint64_t(2)    << SS_SRC_MODE_SHIFT) |
          (uint64_t(7)    << SS_IMM16_SHIFT));
    CHK(s_src_mode, 2);
    CHK(s_imm16,    7);
    end_test();

    // -----------------------------------------------------------------------
    // SET_ADDR_LO R2, imm28=0x0ABCDEF0
    // -----------------------------------------------------------------------
    begin_test("decode_set_addr_lo_r2");
    apply((uint64_t(0x05)      << OPCODE_SHIFT)     |
          (uint64_t(2)          << A_ADDR_REG_SHIFT) |
          (uint64_t(0x0ABCDEF0) << A_IMM28_SHIFT));
    CHK(opcode,    0x05);
    CHK(illegal,   0);
    CHK(a_addr_reg, 2);
    CHK(a_imm28,   0x0ABCDEF0);
    end_test();

    // -----------------------------------------------------------------------
    // SET_ADDR_HI R3, imm28=0x0000123
    // -----------------------------------------------------------------------
    begin_test("decode_set_addr_hi_r3");
    apply((uint64_t(0x06)    << OPCODE_SHIFT)     |
          (uint64_t(3)        << A_ADDR_REG_SHIFT) |
          (uint64_t(0x0000123)<< A_IMM28_SHIFT));
    CHK(opcode,    0x06);
    CHK(a_addr_reg, 3);
    CHK(a_imm28,   0x0000123);
    end_test();

    // -----------------------------------------------------------------------
    // LOAD ABUF, sram_off=10, xfer_len=16, addr_reg=1, dram_off=4
    // -----------------------------------------------------------------------
    begin_test("decode_load_abuf");
    apply((uint64_t(0x07) << OPCODE_SHIFT)   |
          (uint64_t(0)    << M_BUF_ID_SHIFT)  |
          (uint64_t(10)   << M_SRAM_OFF_SHIFT)|
          (uint64_t(16)   << M_XFER_LEN_SHIFT)|
          (uint64_t(1)    << M_ADDR_REG_SHIFT)|
          (uint64_t(4)    << M_DRAM_OFF_SHIFT));
    CHK(opcode,    0x07);
    CHK(illegal,   0);
    CHK(m_buf_id,  0);    // BUF_ABUF
    CHK(m_sram_off,10);
    CHK(m_xfer_len,16);
    CHK(m_addr_reg,1);
    CHK(m_dram_off,4);
    end_test();

    // -----------------------------------------------------------------------
    // STORE WBUF, sram_off=0, xfer_len=8, addr_reg=0, dram_off=0
    // -----------------------------------------------------------------------
    begin_test("decode_store_wbuf");
    apply((uint64_t(0x08) << OPCODE_SHIFT)   |
          (uint64_t(1)    << M_BUF_ID_SHIFT)  |
          (uint64_t(0)    << M_SRAM_OFF_SHIFT)|
          (uint64_t(8)    << M_XFER_LEN_SHIFT)|
          (uint64_t(0)    << M_ADDR_REG_SHIFT)|
          (uint64_t(0)    << M_DRAM_OFF_SHIFT));
    CHK(opcode,    0x08);
    CHK(illegal,   0);
    CHK(m_buf_id,  1);    // BUF_WBUF
    CHK(m_xfer_len,8);
    end_test();

    // -----------------------------------------------------------------------
    // BUF_COPY ABUF→WBUF, src_off=0, dst_off=0, length=32, src_rows=2, transpose=1
    // -----------------------------------------------------------------------
    begin_test("decode_buf_copy_transpose");
    apply((uint64_t(0x09) << OPCODE_SHIFT)    |
          (uint64_t(0)    << B_SRC_BUF_SHIFT)  |
          (uint64_t(0)    << B_SRC_OFF_SHIFT)  |
          (uint64_t(1)    << B_DST_BUF_SHIFT)  |
          (uint64_t(0)    << B_DST_OFF_SHIFT)  |
          (uint64_t(32)   << B_LENGTH_SHIFT)   |
          (uint64_t(2)    << B_SRC_ROWS_SHIFT) |
          (uint64_t(1)    << B_TRANSPOSE_SHIFT));
    CHK(opcode,     0x09);
    CHK(illegal,    0);
    CHK(b_src_buf,  0);   // ABUF
    CHK(b_dst_buf,  1);   // WBUF
    CHK(b_length,   32);
    CHK(b_src_rows, 2);
    CHK(b_transpose,1);
    end_test();

    // -----------------------------------------------------------------------
    // MATMUL ABUF[0], WBUF[0] → ACCUM[0], sreg=3, flags=1 (accumulate)
    // -----------------------------------------------------------------------
    begin_test("decode_matmul_accumulate");
    apply((uint64_t(0x0A) << OPCODE_SHIFT)      |
          (uint64_t(0)    << R_SRC1_BUF_SHIFT)  |  // ABUF
          (uint64_t(0)    << R_SRC1_OFF_SHIFT)  |
          (uint64_t(1)    << R_SRC2_BUF_SHIFT)  |  // WBUF
          (uint64_t(0)    << R_SRC2_OFF_SHIFT)  |
          (uint64_t(2)    << R_DST_BUF_SHIFT)   |  // ACCUM
          (uint64_t(0)    << R_DST_OFF_SHIFT)   |
          (uint64_t(3)    << R_SREG_SHIFT)       |
          (uint64_t(1)    << R_FLAGS_SHIFT));
    CHK(opcode,  0x0A);
    CHK(illegal, 0);
    CHK(src1_buf,0);
    CHK(src2_buf,1);
    CHK(dst_buf, 2);
    CHK(sreg,    3);
    CHK(flags,   1);
    CHK(gemv,    0);
    end_test();

    // Only the first source of GELU with S13, S14 or S15 can select a
    // single-row SFU operation. Ordinary GELU ignores those register IDs.
    begin_test("decode_row_sfu_escape");
    for (uint64_t reg = 0; reg < 16; ++reg) {
        const uint64_t word = (uint64_t(0x1B) << OPCODE_SHIFT) |
                              (reg << R_SREG_SHIFT) | 1;
        apply(word);
        CHK(illegal, 0);
        CHK(src1_buf, 0);
        apply(word | (uint64_t(3) << R_SRC1_BUF_SHIFT));
        CHK(illegal, reg < 13);
        CHK(src1_buf, 3);
        CHK(sreg, reg);
        CHK(gemv, 0);
        apply(word | (uint64_t(3) << R_SRC2_BUF_SHIFT));
        CHK(illegal, 1);
        apply(word | (uint64_t(3) << R_DST_BUF_SHIFT));
        CHK(illegal, 1);
    }
    end_test();

    // The two reserved-source MATMUL pairs select independent engines.
    // S12 and S15 alone still select an ordinary array multiply.
    begin_test("decode_vector_escape");
    for (uint64_t reg = 0; reg < 16; ++reg) {
        const uint64_t word = (uint64_t(0x0A) << OPCODE_SHIFT) |
                              (uint64_t(2) << R_DST_BUF_SHIFT) | (reg << R_SREG_SHIFT);
        apply(word | (uint64_t(1) << R_SRC2_BUF_SHIFT));
        CHK(illegal, 0);
        CHK(gemv, 0);
        CHK(stream_gemv, 0);
        apply(word | (uint64_t(3) << R_SRC2_BUF_SHIFT));
        CHK(illegal, reg != 15 && reg != 12);
        CHK(gemv, reg == 15);
        CHK(stream_gemv, reg == 12);
        if (reg == 15) CHK(src2_buf, 1);
    }
    for (uint64_t reg : {12, 15}) {
        apply((uint64_t(0x0B) << OPCODE_SHIFT) | (uint64_t(3) << R_SRC2_BUF_SHIFT) |
              (reg << R_SREG_SHIFT));
        CHK(illegal, 1);
        CHK(gemv, 0);
        CHK(stream_gemv, 0);
    }
    end_test();

    // -----------------------------------------------------------------------
    // REQUANT ACCUM[5] → ABUF[10], sreg=0
    // -----------------------------------------------------------------------
    begin_test("decode_requant");
    apply((uint64_t(0x0B) << OPCODE_SHIFT)     |
          (uint64_t(2)    << R_SRC1_BUF_SHIFT) |  // ACCUM
          (uint64_t(5)    << R_SRC1_OFF_SHIFT) |
          (uint64_t(0)    << R_DST_BUF_SHIFT)  |  // ABUF
          (uint64_t(10)   << R_DST_OFF_SHIFT)  |
          (uint64_t(0)    << R_SREG_SHIFT));
    CHK(opcode,  0x0B);
    CHK(illegal, 0);
    CHK(src1_buf,2);
    CHK(src1_off,5);
    CHK(dst_buf, 0);
    CHK(dst_off, 10);
    end_test();

    // -----------------------------------------------------------------------
    // SCALE_MUL (0x0C)
    // -----------------------------------------------------------------------
    begin_test("decode_scale_mul");
    apply((uint64_t(0x0C) << OPCODE_SHIFT)     |
          (uint64_t(2)    << R_SRC1_BUF_SHIFT) |  // ACCUM
          (uint64_t(0)    << R_SRC1_OFF_SHIFT) |
          (uint64_t(2)    << R_DST_BUF_SHIFT)  |  // ACCUM
          (uint64_t(0)    << R_DST_OFF_SHIFT)  |
          (uint64_t(1)    << R_SREG_SHIFT));
    CHK(opcode, 0x0C);
    CHK(illegal,0);
    CHK(sreg,   1);
    end_test();

    // -----------------------------------------------------------------------
    // VADD ABUF[0] + ABUF[16] → ABUF[32], sreg=0
    // -----------------------------------------------------------------------
    begin_test("decode_vadd");
    apply((uint64_t(0x0D) << OPCODE_SHIFT)     |
          (uint64_t(0)    << R_SRC1_BUF_SHIFT) |  // ABUF
          (uint64_t(0)    << R_SRC1_OFF_SHIFT) |
          (uint64_t(0)    << R_SRC2_BUF_SHIFT) |  // ABUF
          (uint64_t(16)   << R_SRC2_OFF_SHIFT) |
          (uint64_t(0)    << R_DST_BUF_SHIFT)  |
          (uint64_t(32)   << R_DST_OFF_SHIFT));
    CHK(opcode,  0x0D);
    CHK(illegal, 0);
    CHK(src2_off,16);
    CHK(dst_off, 32);
    end_test();

    // Generation-1 SFU encodings remain reserved slots but are illegal.
    {
      static const uint64_t kRetiredSfu[] = {0x0E, 0x0F, 0x10, 0x12, 0x15, 0x16};
      char nm[48];
      for (uint64_t op : kRetiredSfu) {
        std::snprintf(nm, sizeof(nm), "decode_retired_sfu_0x%02llx",
                      static_cast<unsigned long long>(op));
        begin_test(nm);
        apply(op << OPCODE_SHIFT);
        CHK(opcode, op);
        CHK(illegal, 1);
        end_test();
      }
    }

    // -----------------------------------------------------------------------
    // REQUANT_PC / DEQUANT_ADD remain legal helper instructions.
    // -----------------------------------------------------------------------
    begin_test("decode_requant_pc");
    apply(uint64_t(0x11) << OPCODE_SHIFT);
    CHK(opcode,  0x11);
    CHK(illegal, 0);
    end_test();

    begin_test("decode_dequant_add");
    apply((uint64_t(0x13) << OPCODE_SHIFT)      |
          (uint64_t(2)    << R_SRC1_BUF_SHIFT)  |
          (uint64_t(9)    << R_SRC1_OFF_SHIFT)  |
          (uint64_t(0)    << R_SRC2_BUF_SHIFT)  |
          (uint64_t(11)   << R_SRC2_OFF_SHIFT)  |
          (uint64_t(0)    << R_DST_BUF_SHIFT)   |
          (uint64_t(13)   << R_DST_OFF_SHIFT)   |
          (uint64_t(2)    << R_SREG_SHIFT));
    CHK(opcode,   0x13);
    CHK(illegal,  0);
    CHK(src1_off, 9);
    CHK(src2_off, 11);
    CHK(dst_off,  13);
    end_test();

    // -----------------------------------------------------------------------
    // CONFIG_ATTN is legal and its reserved fields are checked.
    // -----------------------------------------------------------------------
    begin_test("decode_config_attn");
    apply((uint64_t(0x14) << OPCODE_SHIFT) |
          (uint64_t(19)   << ATTN_QUERY_ROW_BASE_SHIFT) |
          (uint64_t(48)   << ATTN_VALID_KV_LEN_SHIFT) |
          (uint64_t(0b11) << ATTN_MODE_SHIFT));
    CHK(opcode,  0x14);
    CHK(illegal, 0);
    CHK(attn_query_row_base, 19);
    CHK(attn_valid_kv_len, 48);
    CHK(attn_mode, 0b11);
    end_test();

    begin_test("decode_config_attn_reserved_bits");
    apply((uint64_t(0x14) << OPCODE_SHIFT) | uint64_t(1));
    CHK(opcode, 0x14);
    CHK(illegal, 1);
    end_test();

    // -----------------------------------------------------------------------
    // gen-2 FP32 ops (frozen ISA, software/docs/isa_generation_freeze.md):
    // 0x17-0x1B / 0x1D-0x1F decode LEGAL with full R-type fields; only
    // 0x1C SOFTMAX_FP32 stays reserved → illegal=1.
    // -----------------------------------------------------------------------
    {
      static const uint64_t kGen2[8] =
          {0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1D, 0x1E, 0x1F};
      char nm[40];
      for (int i = 0; i < 8; i++) {
        uint64_t op = kGen2[i];
        snprintf(nm, sizeof(nm), "decode_gen2_legal_0x%02llX",
                 (unsigned long long)op);
        begin_test(nm);
        apply((op         << OPCODE_SHIFT)      |
              (uint64_t(2) << R_SRC1_BUF_SHIFT) |
              (uint64_t(7) << R_SRC1_OFF_SHIFT) |
              (uint64_t(1) << R_SRC2_BUF_SHIFT) |
              (uint64_t(8) << R_SRC2_OFF_SHIFT) |
              (uint64_t(0) << R_DST_BUF_SHIFT)  |
              (uint64_t(9) << R_DST_OFF_SHIFT)  |
              (uint64_t(5) << R_SREG_SHIFT)     |
              (uint64_t(1) << R_FLAGS_SHIFT));
        CHK(opcode,   op);
        CHK(illegal,  0);
        CHK(src1_buf, 2);
        CHK(src2_buf, 1);
        CHK(dst_off,  9);
        CHK(sreg,     5);
        CHK(flags,    1);
        end_test();
      }
    }

    // 0x1C SOFTMAX_FP32 is the only reserved opcode now.
    begin_test("decode_reserved_opcode_0x1C");
    apply(uint64_t(0x1C) << OPCODE_SHIFT);
    CHK(opcode,  0x1C);
    CHK(illegal, 1);
    end_test();

    // gen-2 ops must still reject reserved buffer ID 0b11 (R-type buf check).
    begin_test("decode_illegal_buf_gen2_src1_0b11");
    apply((uint64_t(0x1F) << OPCODE_SHIFT) |       // MAX_ABS_REDUCE_FP32
          (uint64_t(3)    << R_SRC1_BUF_SHIFT));    // 0b11 = reserved
    CHK(illegal, 1);
    end_test();

    // -----------------------------------------------------------------------
    // R-type with dst_buf=0b11 → illegal=1
    // -----------------------------------------------------------------------
    begin_test("decode_illegal_buf_dst_0b11");
    apply((uint64_t(0x0A) << OPCODE_SHIFT)    |  // MATMUL
          (uint64_t(0)    << R_SRC1_BUF_SHIFT)|
          (uint64_t(1)    << R_SRC2_BUF_SHIFT)|
          (uint64_t(3)    << R_DST_BUF_SHIFT));   // 0b11 = reserved
    CHK(illegal, 1);
    end_test();

    // -----------------------------------------------------------------------
    // New legal R-type opcodes must still reject reserved buffer IDs
    // -----------------------------------------------------------------------
    begin_test("decode_illegal_buf_dequant_add_dst_0b11");
    apply((uint64_t(0x13) << OPCODE_SHIFT)    |
          (uint64_t(2)    << R_SRC1_BUF_SHIFT)|
          (uint64_t(0)    << R_SRC2_BUF_SHIFT)|
          (uint64_t(3)    << R_DST_BUF_SHIFT));
    CHK(illegal, 1);
    end_test();

    // -----------------------------------------------------------------------
    // M-type (LOAD) with buf_id=0b11 → illegal=1
    // -----------------------------------------------------------------------
    begin_test("decode_illegal_buf_m_type_0b11");
    apply((uint64_t(0x07) << OPCODE_SHIFT) |  // LOAD
          (uint64_t(3)    << M_BUF_ID_SHIFT)); // 0b11 = reserved
    CHK(illegal, 1);
    end_test();

    // -----------------------------------------------------------------------
    // B-type with src_buf=0b11 → illegal=1
    // -----------------------------------------------------------------------
    begin_test("decode_illegal_buf_b_src_0b11");
    apply((uint64_t(0x09) << OPCODE_SHIFT)   |  // BUF_COPY
          (uint64_t(3)    << B_SRC_BUF_SHIFT)); // 0b11 = reserved
    CHK(illegal, 1);
    end_test();

    // -----------------------------------------------------------------------
    // NOP has no payload — should not set illegal
    // -----------------------------------------------------------------------
    begin_test("decode_nop_all_zeros_body");
    apply(uint64_t(0x00) << OPCODE_SHIFT);
    CHK(illegal, 0);
    CHK(opcode,  0x00);
    end_test();

    run_reserved_encoding_matrix();

    // -----------------------------------------------------------------------
    printf("\n%d / %d tests passed\n", tests_pass, tests_run);
    tbcov::model_destroying();  // coverage flush while the model is alive
    delete g_dut;
    if (tests_pass != tests_run) std::exit(1);
    return 0;
}
