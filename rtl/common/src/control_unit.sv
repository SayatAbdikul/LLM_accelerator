// Control unit -- in-order issue stage FSM.
//
// Orchestrates instruction fetch, decode (via external decode_unit), and
// execution.  All issue-stage instructions execute here; long-latency
// instructions are dispatched to execution units via one-cycle dispatch pulses.
//
// FSM states:
//   IDLE        — awaiting start pulse
//   FETCH       — fetch_req asserted, waiting for insn_valid pulse
//   ISSUE       — decode + execute one instruction (1 cycle)
//   SYNC_WAIT   — barrier: stall until selected units drain
//   DISP_WAIT   -- waiting for a blocking helper op to complete
//   HALT        — terminal: done=1 (entered only with every engine idle)
//   FAULT       — terminal: fault=1
//
// HALT is an implicit full barrier: OP_HALT stays in ISSUE until the DMA,
// systolic, SFU and helper engines are all idle, so `done` means that every
// side effect of the program is complete, and a fault raised by an engine that
// was still in flight when HALT was decoded is reported (fault=1, done=0).
//
// Stage D: DMA LOAD/STORE, systolic MATMUL, blocking helper ops, and the first
// asynchronous SFU ops (SOFTMAX / LAYERNORM / GELU) are supported.
// Remaining legal-but-unimplemented helper/SFU instructions fault as
// FAULT_UNSUPPORTED_OP.

`ifndef CONTROL_UNIT_SV
`define CONTROL_UNIT_SV

`include "taccel_pkg.sv"

module control_unit
  import taccel_pkg::*;
#(
  // DMA || Systolic is the one concurrency this core permits (the weight-prefetch
  // lever). A running vector MATMUL also permits a disjoint WBUF LOAD.
  // Vector launch still waits for the preceding DMA in all cases.
  //
  // It USED TO BE UNSAFE, and the history matters because the failure was silent.
  // The two engines shared ONE Port-A bus with a fixed-priority mux and no
  // backpressure, so while the DMA streamed weights the systolic's ACCUM drain
  // writes were DISCARDED — 257,406 lost ST_DRAIN_WR writes per 124M b16 decode
  // step, every matmul corrupted, with no fault and no counter. The byte-exact
  // test gate could not see it: the tiny model never overlaps the two engines,
  // so its co-busy denominator is ZERO.
  //
  // It is now SAFE BY CONSTRUCTION. ABUF/WBUF/ACCUM are three separate dual-port
  // macros, so the systolic has its own Port-S channel into sram_subsystem and
  // the request is fanned out per buffer: DMA→WBUF and systolic→ACCUM address
  // DIFFERENT macros and both complete in the same cycle. The engines were never
  // contending for memory, only for a wire. Same-buffer contention — which a
  // fan-out cannot resolve — raises `s_collision` and FAULTS, so it can never
  // again pass silently.
  //
  // Set to 0 to serialize them anyway: a ~7% slower machine, kept as the
  // drop-free A/B reference (see the run_program_noovl Makefile target) and as a
  // safe-mode fallback.
  parameter bit SYS_DMA_OVERLAP = 1'b1,
  parameter bit GEMV_ENABLE = 1'b1,
  parameter bit STREAM_GEMV_ENABLE = 1'b0
) (
  input  logic          clk,
  input  logic          rst_n,
  input  logic          start,

  // --- Fetch interface ---
  output logic [55:0]   pc,
  output logic          fetch_req,   // combinational, held in S_FETCH
  input  logic          insn_valid,  // 1-cycle pulse when instruction ready

  // --- Decoded instruction (stable after insn_valid; registered in top) ---
  input  decoded_insn_t insn,

  // --- Register file write ports ---
  output logic          scale_we,
  output logic [3:0]    scale_waddr,
  output logic [15:0]   scale_wdata,

  output logic          addr_lo_we,
  output logic          addr_hi_we,
  output logic [1:0]    addr_wsel,
  output logic [27:0]   addr_imm28,

  output logic          tile_we,
  output logic [9:0]    tile_m_in,
  output logic [9:0]    tile_n_in,
  output logic [9:0]    tile_k_in,
  output logic [11:0]   m_exact_in,

  output logic          attn_we,
  output logic [11:0]   attn_query_row_base_in,
  output logic [11:0]   attn_valid_kv_len_in,
  output logic [1:0]    attn_mode_in,

  // --- Register file read-back ---
  input  logic          tile_valid,
  input  logic [9:0]    tile_n,
  input  logic [9:0]    tile_k,
  input  logic          attn_valid,
  input  logic [11:0]   attn_valid_kv_len,
  input  logic [1:0]    attn_mode,

  // --- Dispatch to execution units (1-cycle pulses) ---
  output logic          dma_dispatch,
  output logic          sys_dispatch,
  output logic          sfu_dispatch,
  output logic          helper_dispatch,

  // --- Execution unit status ---
  input  logic          dma_busy,
  input  logic          sys_busy,
  input  logic          gemv_busy,
  input  logic          stream_addr_aligned,
  output logic [15:0]   stream_beats,
  input  logic          sfu_busy,
  input  logic          helper_busy,

  // --- External fault path from fetch / DMA / top-level memory plumbing ---
  input  logic          ext_fault,
  input  logic [3:0]    ext_fault_code,

  // --- Status outputs ---
  output logic          done,
  output logic          fault,
  output logic [3:0]    fault_code,

  // --- Internal-only observability hooks for the Verilator program runner ---
  output logic          obs_retire_pulse,
  output logic [55:0]   obs_retire_pc,
  output logic [4:0]    obs_retire_opcode,
  output logic          obs_ctrl_fault_pulse,
  output logic [3:0]    obs_ctrl_fault_code,
  output logic [55:0]   obs_ctrl_fault_pc,
  output logic [4:0]    obs_ctrl_fault_opcode,
  output logic          obs_sync_wait_dma,
  output logic          obs_sync_wait_sys,
  output logic          obs_sync_wait_sfu
);

  // -------------------------------------------------------------------------
  // FSM state encoding
  // -------------------------------------------------------------------------
  typedef enum logic [2:0] {
    S_IDLE      = 3'd0,
    S_FETCH     = 3'd1,
    S_ISSUE     = 3'd2,
    S_SYNC_WAIT = 3'd3,
    S_DISP_WAIT = 3'd4,
    S_HALT      = 3'd5,
    S_FAULT     = 3'd6
  } ctrl_state_t;

  ctrl_state_t  state;
  logic [55:0]  pc_reg;
  logic [2:0]   sync_mask_q;  // latched resource_mask for SYNC_WAIT
  logic [3:0]   fault_code_r; // latched fault code

  assign pc         = pc_reg;
  assign fault_code = fault_code_r;

  // -------------------------------------------------------------------------
  // Pre-computed combinational helpers
  // -------------------------------------------------------------------------
  // Checks whether the units specified in mask are all idle. SYNC only tracks
  // architecturally asynchronous resources; Phase C helpers stay blocking and
  // therefore do not participate in the mask.
  logic sync_clear_q;   // for SYNC_WAIT: uses latched mask
  logic sync_clear_now; // for ISSUE: uses current insn mask

  assign sync_clear_q   = ((sync_mask_q & {sfu_busy, sys_busy, dma_busy}) == 3'b000);
  assign sync_clear_now = ((insn.sync_mask & {sfu_busy, sys_busy, dma_busy}) == 3'b000);

  logic [14:0] attn_softmax_key_cols_w;
  logic [14:0] attn_valid_kv_len_ext_w;
  logic        config_attn_valid_now;
  logic        masked_attn_valid_now;
  logic        is_masked_sfu_op_w;

  assign is_masked_sfu_op_w = (insn.opcode == OP_MASKED_SOFTMAX_FP32);
  assign attn_softmax_key_cols_w = (({5'h0, tile_n} + 15'd1) << 4);
  assign attn_valid_kv_len_ext_w = {3'h0, attn_valid_kv_len};

  assign config_attn_valid_now = tile_valid &&
                                 (insn.attn_mode != 2'b00) &&
                                 (insn.attn_valid_kv_len != 12'h000);

  always_comb begin
    masked_attn_valid_now = tile_valid &&
                            attn_valid &&
                            (attn_mode != 2'b00) &&
                            (attn_valid_kv_len != 12'h000);

    if (masked_attn_valid_now) begin
      if (attn_mode == 2'b10)
        masked_attn_valid_now = (attn_softmax_key_cols_w == attn_valid_kv_len_ext_w);
      else if (attn_mode[0])
        masked_attn_valid_now = (attn_softmax_key_cols_w >= attn_valid_kv_len_ext_w);
    end
  end

  // -------------------------------------------------------------------------
  // Helper: legal ISA operations and parameterizations that are not yet
  // implemented in the current RTL.
  // -------------------------------------------------------------------------
  function automatic logic unsupported_op(
    input logic [4:0]  op,
    input logic [1:0]  s_src_mode,
    input logic        fp_flags
  );
    begin
      case (op)
        OP_SET_SCALE:
          unsupported_op = (s_src_mode != 2'b00);

        // gen-2 FP32 sub-layer ops (frozen ISA). Only flags=1 (FP16
        // storage — the W8A16 conformance path) is implemented; flags=0
        // (FP32/W8A32 storage) is permanently out of scope. P2 implements
        // the SFU datapaths for 0x19/0x1A/0x1B; the remaining ops land in
        // P3-P5 and stay unsupported regardless of flags until then.
        // 0x1C SOFTMAX_FP32 is illegal (decode), not here.
        // All 8 normative gen-2 FP32 ops implemented (P2-P5). Only
        // flags=1 (FP16 storage, W8A16 conformance path) is supported;
        // flags=0 (FP32/W8A32 storage) stays out of scope. 0x1C is
        // illegal (decode), not here.
        OP_VADD_FP32,
        OP_LAYERNORM_FP32,
        OP_GELU_FP32,
        OP_DEQUANT_ACCUM_FP32,
        OP_QUANT_FP32_INT8,
        OP_MASKED_SOFTMAX_FP32,
        OP_DEQUANT_ACCUM_FP32_SCALED,
        OP_MAX_ABS_REDUCE_FP32:
          unsupported_op = (fp_flags == 1'b0);

        default:
          unsupported_op = 1'b0;
      endcase
    end
  endfunction

  // Opcodes that decode_unit marks illegal because of the opcode itself (as
  // opposed to a reserved buffer id or a reserved CONFIG_ATTN bit). Must list
  // the same opcodes as decode_unit's illegal_opcode.
  function automatic logic retired_or_reserved_opcode(input logic [4:0] opcode);
    begin
      retired_or_reserved_opcode =
          (opcode == 5'h1C) ||
          (opcode == OP_SOFTMAX) || (opcode == OP_LAYERNORM) || (opcode == OP_GELU) ||
          (opcode == OP_SOFTMAX_ATTNV) ||
          (opcode == OP_MASKED_SOFTMAX) || (opcode == OP_MASKED_SOFTMAX_ATTNV);
    end
  endfunction

  // MATMUL buffer placements that are rejected when the MATMUL is issued. The
  // golden model accepts some of them (see software/docs/isa_spec.md, "MATMUL
  // operand buffers"); the RTL used to dispatch all of them without a fault:
  //   * an operand in ACCUM: the operands are INT8 rows, ACCUM holds INT32
  //     results (the golden model refuses these as well);
  //   * a destination outside ACCUM: the result is drained one output tile at
  //     a time, so a destination that overlaps an operand in ABUF/WBUF
  //     overwrote rows that later output tiles still had to read (wrong
  //     product). A destination that overlaps no operand row produced the
  //     golden model's bytes, but row ranges are not compared here and ACCUM
  //     is the only destination with a consumer and a verification gate, so
  //     every other destination is rejected;
  //   * both operands in WBUF with more than one K tile (wrong product): src1
  //     is read through the shared Port B and src2 through Port W, and both
  //     are WBUF's one read port (sram_subsystem lets Port W win). They only
  //     meet while the next K tile of src1 is prefetched under the src2
  //     stream, so a single K tile (tile_k == 0) is fine.
  // Qualified with tile_valid so that a MATMUL without CONFIG_TILE keeps
  // reporting FAULT_NO_CONFIG. A reserved buffer id is insn.illegal
  // (FAULT_BAD_BUF) and never gets here.
  // Check the vector shape once on CONFIG_TILE, in lockstep with the
  // register file. Other operations keep their existing CONFIG semantics.
  logic gemv_shape_ok_q;
  logic tile_int4_q;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) tile_int4_q <= 1'b0;
    else if (tile_we) tile_int4_q <= insn.c_weight_int4;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n)
      gemv_shape_ok_q <= 1'b0;
    else if (tile_we)
      gemv_shape_ok_q <= !insn.c_weight_int4 && (insn.c_tile_m == 0) &&
                         (insn.c_m_exact == 1) && (insn.c_tile_n < 60) &&
                         ((insn.c_tile_k == 0) || (insn.c_tile_k == 1) ||
                          (insn.c_tile_k == 3));
  end

  // Validate all three half-open spans before dispatch. One strip reads
  // 16 keys and writes four rows of four scores. Widen to prevent offset
  // wraparound, including malformed words with 16'hffff offsets.
  logic [16:0] gemv_strips, gemv_key_rows;
  logic gemv_unsupported;
  assign gemv_strips = {7'd0, tile_n} + 17'd1;
  assign gemv_key_rows = (tile_k == 3) ? (gemv_strips << 6) :
                         (tile_k == 1) ? (gemv_strips << 5) : (gemv_strips << 4);
  assign gemv_unsupported = !GEMV_ENABLE || !gemv_shape_ok_q || insn.flags ||
      (insn.src1_buf != BUF_ABUF) ||
      ({1'b0, insn.src1_off} + {7'd0, tile_k} + 17'd1 > 17'(ABUF_ROWS)) ||
      ({1'b0, insn.src2_off} + gemv_key_rows > 17'(WBUF_ROWS)) ||
      ({1'b0, insn.dst_off} + (gemv_strips << 2) > 17'(ACCUM_ROWS));

  // MATMUL.S consumes a contiguous K x N byte tile at R0. Compute its
  // length at CONFIG, before dispatch. Retain the carry for 1024 x 64
  // tiles. Never truncate a too-large product into a valid DMA request.
  logic [16:0] stream_tiles_q;
  logic stream_shape_ok_q, stream_unsupported;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      stream_shape_ok_q <= 0;
      stream_tiles_q <= 0;
    end else if (tile_we) begin
      stream_shape_ok_q <= insn.c_tile_m == 0 && insn.c_m_exact == 1 &&
                           !insn.c_weight_int4 && insn.c_tile_n < 64;
      stream_tiles_q <= (17'(insn.c_tile_n[5:0]) + 17'd1) *
                        (17'(insn.c_tile_k) + 17'd1);
    end
  end
  assign stream_beats = STREAM_GEMV_ENABLE ? {stream_tiles_q[11:0], 4'd0} : 16'd0;
  assign stream_unsupported = !STREAM_GEMV_ENABLE || !stream_shape_ok_q ||
      stream_tiles_q > 17'(WBUF_ROWS / 16) || !stream_addr_aligned ||
      insn.src1_buf != BUF_ABUF || insn.src2_off != 0 || insn.flags ||
      ({1'b0, insn.src1_off} + {7'd0, tile_k} + 17'd1 > 17'(ABUF_ROWS)) ||
      ({1'b0, insn.dst_off} + (gemv_strips << 2) > 17'(ACCUM_ROWS));

  logic matmul_unsupported_now;
  assign matmul_unsupported_now =
      (insn.opcode == OP_MATMUL) && tile_valid &&
      ((insn.gemv && gemv_unsupported) ||
       (insn.stream_gemv && stream_unsupported) ||
       (insn.src1_buf == BUF_ACCUM) || (insn.src2_buf == BUF_ACCUM) ||
       (insn.dst_buf != BUF_ACCUM) ||
       ((insn.src1_buf == BUF_WBUF) && (insn.src2_buf == BUF_WBUF) &&
        (tile_k != 10'h0)));

  logic unsupported_now;
  assign unsupported_now = unsupported_op(insn.opcode, insn.s_src_mode, insn.flags) ||
                           (tile_valid && tile_int4_q && insn.opcode == OP_GELU_FP32 &&
                            insn.src1_buf == 2'b11) ||
                           matmul_unsupported_now;

  // Save the complete key span at vector issue. CONFIG_TILE can change
  // while the engine is busy. Both spans are in 16-byte WBUF rows with
  // an exclusive upper bound, so adjacent slots may be used concurrently.
  logic [16:0] key_begin_q, key_end_q;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      key_begin_q <= '0;
      key_end_q   <= '0;
    end else if (sys_dispatch && insn.gemv) begin
      key_begin_q <= {1'b0, insn.src2_off};
      key_end_q   <= {1'b0, insn.src2_off} + gemv_key_rows;
    end
  end

  // Vector keys use Port W. DMA can fill a different slot through Port A
  // while the vector engine writes its scores to ACCUM through Port S.
  logic [16:0] load_begin, load_end;
  logic key_prefetch_ok;
  assign load_begin = {1'b0, insn.m_sram_off};
  assign load_end   = load_begin + {1'b0, insn.m_xfer_len};
  assign key_prefetch_ok = GEMV_ENABLE && SYS_DMA_OVERLAP &&
      (insn.opcode == OP_LOAD) && (insn.m_buf_id == BUF_WBUF) &&
      !insn.m_transpose && (insn.m_xfer_len != 0) && (load_end <= 17'(WBUF_ROWS)) &&
      ((load_end <= key_begin_q) || (load_begin >= key_end_q));

  // Retirement and dispatch MUST use the same readiness checks. Otherwise
  // the PC can advance while an engine silently drops its dispatch pulse.
  logic dma_ready_now, sys_ready_now;
  assign dma_ready_now = !sfu_busy && !dma_busy && !helper_busy &&
                         (!gemv_busy || key_prefetch_ok) && (SYS_DMA_OVERLAP || !sys_busy);
  assign sys_ready_now = !sys_busy && !sfu_busy && !helper_busy &&
                         ((SYS_DMA_OVERLAP && !insn.gemv && !insn.stream_gemv) || !dma_busy);

  // -------------------------------------------------------------------------
  // Sequential FSM + registers
  // -------------------------------------------------------------------------
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state        <= S_IDLE;
      pc_reg       <= 56'h0;
      sync_mask_q  <= 3'h0;
      fault_code_r <= 4'h0;
      obs_retire_pulse     <= 1'b0;
      obs_retire_pc        <= 56'h0;
      obs_retire_opcode    <= 5'h0;
      obs_ctrl_fault_pulse <= 1'b0;
      obs_ctrl_fault_code  <= 4'h0;
      obs_ctrl_fault_pc    <= 56'h0;
      obs_ctrl_fault_opcode <= 5'h0;

    end else begin
      obs_retire_pulse     <= 1'b0;
      obs_ctrl_fault_pulse <= 1'b0;

      case (state)

        // ------------------------------------------------------------------
        S_IDLE:
          if (start) begin
            pc_reg <= 56'h0;
            state  <= S_FETCH;
          end

        // ------------------------------------------------------------------
        // Stay in FETCH until insn_valid pulse.  The instruction is already
        // registered into insn_data_q in taccel_top on this same posedge, so
        // insn is valid on the NEXT cycle (S_ISSUE).
        S_FETCH:
          if (ext_fault) begin
            fault_code_r <= ext_fault_code;
            state        <= S_FAULT;
          end else if (insn_valid)
            state <= S_ISSUE;

        // ------------------------------------------------------------------
        S_ISSUE: begin
          if (ext_fault) begin
            fault_code_r <= ext_fault_code;
            state        <= S_FAULT;
          end else if (insn.illegal) begin
            if (retired_or_reserved_opcode(insn.opcode)) begin
              // Reserved 0x1C SOFTMAX_FP32 and the six retired generation-1
              // SFU opcodes: FAULT_ILLEGAL_OP, whatever their buffer fields
              // hold (decode_unit does not check buffer ids for them).
              fault_code_r <= 4'(FAULT_ILLEGAL_OP);
              obs_ctrl_fault_code <= 4'(FAULT_ILLEGAL_OP);
            end else if (insn.opcode == OP_CONFIG_ATTN) begin
              fault_code_r <= 4'(FAULT_ILLEGAL_OP);
              obs_ctrl_fault_code <= 4'(FAULT_ILLEGAL_OP);
            end else begin
              fault_code_r <= 4'(FAULT_BAD_BUF);
              obs_ctrl_fault_code <= 4'(FAULT_BAD_BUF);
            end
            obs_ctrl_fault_pulse  <= 1'b1;
            obs_ctrl_fault_pc     <= pc_reg;
            obs_ctrl_fault_opcode <= insn.opcode;
            state        <= S_FAULT;
          end else if (unsupported_now) begin
            fault_code_r <= 4'(FAULT_UNSUPPORTED_OP);
            obs_ctrl_fault_pulse  <= 1'b1;
            obs_ctrl_fault_code   <= 4'(FAULT_UNSUPPORTED_OP);
            obs_ctrl_fault_pc     <= pc_reg;
            obs_ctrl_fault_opcode <= insn.opcode;
            state        <= S_FAULT;
          end else begin
            case (insn.opcode)
              OP_NOP: begin
                obs_retire_pulse  <= 1'b1;
                obs_retire_pc     <= pc_reg;
                obs_retire_opcode <= insn.opcode;
                pc_reg <= pc_reg + 56'h1;
                state  <= S_FETCH;
              end

              // HALT retires only once every engine is idle, i.e. it behaves
              // as if preceded by SYNC(111). Entering S_HALT with a transfer
              // or a MATMUL still in flight asserted `done` early, and because
              // S_HALT is terminal a fault raised by that engine afterwards
              // (e.g. a Port A / Port S collision) was never reported. While
              // waiting here the `ext_fault` check at the top of S_ISSUE stays
              // live. With all engines already idle the timing is unchanged:
              // this is the same retry idiom as the dispatch arms below.
              OP_HALT: begin
                if (dma_busy || sys_busy || helper_busy || sfu_busy) begin
                  state <= S_ISSUE;
                end else begin
                  obs_retire_pulse  <= 1'b1;
                  obs_retire_pc     <= pc_reg;
                  obs_retire_opcode <= insn.opcode;
                  state <= S_HALT;
                end
              end

              OP_SYNC: begin
                if (sync_clear_now) begin
                  obs_retire_pulse  <= 1'b1;
                  obs_retire_pc     <= pc_reg;
                  obs_retire_opcode <= insn.opcode;
                  pc_reg <= pc_reg + 56'h1;
                  state  <= S_FETCH;
                end else begin
                  sync_mask_q <= insn.sync_mask;
                  state       <= S_SYNC_WAIT;
                end
              end

              OP_CONFIG_TILE: begin
                obs_retire_pulse  <= 1'b1;
                obs_retire_pc     <= pc_reg;
                obs_retire_opcode <= insn.opcode;
                pc_reg <= pc_reg + 56'h1;
                state  <= S_FETCH;
              end

              OP_CONFIG_ATTN: begin
                if (!config_attn_valid_now) begin
                  fault_code_r <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pulse  <= 1'b1;
                  obs_ctrl_fault_code   <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pc     <= pc_reg;
                  obs_ctrl_fault_opcode <= insn.opcode;
                  state        <= S_FAULT;
                end else begin
                  obs_retire_pulse  <= 1'b1;
                  obs_retire_pc     <= pc_reg;
                  obs_retire_opcode <= insn.opcode;
                  pc_reg <= pc_reg + 56'h1;
                  state  <= S_FETCH;
                end
              end

              OP_SET_SCALE: begin
                obs_retire_pulse  <= 1'b1;
                obs_retire_pc     <= pc_reg;
                obs_retire_opcode <= insn.opcode;
                pc_reg <= pc_reg + 56'h1;
                state  <= S_FETCH;
              end

              OP_SET_ADDR_LO: begin
                obs_retire_pulse  <= 1'b1;
                obs_retire_pc     <= pc_reg;
                obs_retire_opcode <= insn.opcode;
                pc_reg <= pc_reg + 56'h1;
                state  <= S_FETCH;
              end

              OP_SET_ADDR_HI: begin
                obs_retire_pulse  <= 1'b1;
                obs_retire_pc     <= pc_reg;
                obs_retire_opcode <= insn.opcode;
                pc_reg <= pc_reg + 56'h1;
                state  <= S_FETCH;
              end

              // Blocking helper: do not advance PC until the helper drops busy.
              OP_BUF_COPY: begin
                if (dma_busy || sys_busy || helper_busy || sfu_busy) begin
                  state <= S_ISSUE;
                end else begin
                  state <= S_DISP_WAIT;
                end
              end

              // DMA is architecturally asynchronous. Once the dispatch pulse is
              // emitted, fetch/issue may continue and SYNC(001) becomes the
              // ordering point.  We must wait for the current DMA to reach D_IDLE
              // before dispatching a new LOAD/STORE — the DMA engine silently drops
              // dispatch pulses that arrive while it is active.
              OP_LOAD, OP_STORE: begin
                if (!dma_ready_now) begin
                  state <= S_ISSUE;
                end else begin
                  obs_retire_pulse  <= 1'b1;
                  obs_retire_pc     <= pc_reg;
                  obs_retire_opcode <= insn.opcode;
                  pc_reg <= pc_reg + 56'h1;
                  state  <= S_FETCH;
                end
              end

              OP_REQUANT,
              OP_REQUANT_PC,
              OP_SCALE_MUL,
              OP_VADD,
              OP_DEQUANT_ADD: begin
                if (!tile_valid) begin
                  fault_code_r <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pulse  <= 1'b1;
                  obs_ctrl_fault_code   <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pc     <= pc_reg;
                  obs_ctrl_fault_opcode <= insn.opcode;
                  state        <= S_FAULT;
                end else if (dma_busy || sys_busy || helper_busy || sfu_busy) begin
                  state <= S_ISSUE;
                end else begin
                  state <= S_DISP_WAIT;
                end
              end

              // Systolic matmul is also asynchronous from the control FSM.
              // DST_CLEAR uses SRAM port A; the helper engine holds higher SRAM
              // priority, so MATMUL must not be dispatched while helper is busy
              // or DST_CLEAR writes would be silently dropped.
              OP_MATMUL: begin
                if (!tile_valid) begin
                  fault_code_r <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pulse  <= 1'b1;
                  obs_ctrl_fault_code   <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pc     <= pc_reg;
                  obs_ctrl_fault_opcode <= insn.opcode;
                  state        <= S_FAULT;
                end else if (!sys_ready_now) begin
                  state <= S_ISSUE;
                end else begin
                  obs_retire_pulse  <= 1'b1;
                  obs_retire_pc     <= pc_reg;
                  obs_retire_opcode <= insn.opcode;
                  pc_reg <= pc_reg + 56'h1;
                  state  <= S_FETCH;
                end
              end

              // Stage D SFU ops are architecturally asynchronous. Dispatch once
              // the serialized Stage D resource slot is clear, then advance PC
              // immediately and rely on SYNC(100) for ordering.
              OP_VADD_FP32,
              OP_LAYERNORM_FP32,
              OP_GELU_FP32,
              OP_DEQUANT_ACCUM_FP32,
              OP_QUANT_FP32_INT8,
              OP_MASKED_SOFTMAX_FP32,
              OP_DEQUANT_ACCUM_FP32_SCALED,
              OP_MAX_ABS_REDUCE_FP32: begin
                if (!tile_valid) begin
                  fault_code_r <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pulse  <= 1'b1;
                  obs_ctrl_fault_code   <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pc     <= pc_reg;
                  obs_ctrl_fault_opcode <= insn.opcode;
                  state        <= S_FAULT;
                end else if (is_masked_sfu_op_w && !masked_attn_valid_now) begin
                  fault_code_r <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pulse  <= 1'b1;
                  obs_ctrl_fault_code   <= 4'(FAULT_NO_CONFIG);
                  obs_ctrl_fault_pc     <= pc_reg;
                  obs_ctrl_fault_opcode <= insn.opcode;
                  state        <= S_FAULT;
                end else if (dma_busy || sys_busy || helper_busy || sfu_busy) begin
                  state <= S_ISSUE;
                end else begin
                  obs_retire_pulse  <= 1'b1;
                  obs_retire_pc     <= pc_reg;
                  obs_retire_opcode <= insn.opcode;
                  pc_reg <= pc_reg + 56'h1;
                  state  <= S_FETCH;
                end
              end

              default: begin
                fault_code_r <= 4'(FAULT_ILLEGAL_OP);
                obs_ctrl_fault_pulse  <= 1'b1;
                obs_ctrl_fault_code   <= 4'(FAULT_ILLEGAL_OP);
                obs_ctrl_fault_pc     <= pc_reg;
                obs_ctrl_fault_opcode <= insn.opcode;
                state        <= S_FAULT;
              end
            endcase
          end
        end

        // ------------------------------------------------------------------
        S_SYNC_WAIT: begin
          // A helper fault is delivered through ext_fault while the helper is
          // still busy. A clean completion is observed when helper_busy drops.
          if (ext_fault) begin
            fault_code_r <= ext_fault_code;
            state        <= S_FAULT;
          end else if (sync_clear_q) begin
            obs_retire_pulse  <= 1'b1;
            obs_retire_pc     <= pc_reg;
            obs_retire_opcode <= 5'(OP_SYNC);
            pc_reg <= pc_reg + 56'h1;
            state  <= S_FETCH;
          end
        end

        // ------------------------------------------------------------------
        S_DISP_WAIT: begin
          if (ext_fault) begin
            fault_code_r <= ext_fault_code;
            state        <= S_FAULT;
          end else if (!helper_busy) begin
            obs_retire_pulse  <= 1'b1;
            obs_retire_pc     <= pc_reg;
            obs_retire_opcode <= insn.opcode;
            pc_reg <= pc_reg + 56'h1;
            state  <= S_FETCH;
          end
        end

        // ------------------------------------------------------------------
        // Terminal — held by done/fault outputs. S_HALT need not watch
        // ext_fault: it is entered only with every engine idle (see OP_HALT)
        // and nothing is fetched or dispatched afterwards.
        S_HALT, S_FAULT: ;

        default: state <= S_IDLE;
      endcase
    end
  end

  // -------------------------------------------------------------------------
  // Combinational output logic
  // -------------------------------------------------------------------------
  always_comb begin
    logic helper_ready_now;
    logic sfu_ready_now;

    // Stage D keeps the SFU serialized against the SRAM-using helper, DMA, and
    // systolic paths. Helper dispatch is also blocked while an SFU op is active.
    helper_ready_now = !dma_busy && !sys_busy && !helper_busy && !sfu_busy;
    sfu_ready_now    = !dma_busy && !sys_busy && !helper_busy && !sfu_busy;

    // Defaults
    fetch_req    = 1'b0;
    done         = 1'b0;
    fault        = 1'b0;

    scale_we     = 1'b0;
    scale_waddr  = insn.s_sreg;
    scale_wdata  = insn.s_imm16;

    addr_lo_we   = 1'b0;
    addr_hi_we   = 1'b0;
    addr_wsel    = insn.a_addr_reg;
    addr_imm28   = insn.a_imm28;

    tile_we      = 1'b0;
    tile_m_in    = insn.c_tile_m;
    tile_n_in    = insn.c_tile_n;
    tile_k_in    = insn.c_tile_k;
    m_exact_in   = insn.c_m_exact;

    attn_we      = 1'b0;
    attn_query_row_base_in = insn.attn_query_row_base;
    attn_valid_kv_len_in   = insn.attn_valid_kv_len;
    attn_mode_in           = insn.attn_mode;

    dma_dispatch = 1'b0;
    sys_dispatch = 1'b0;
    sfu_dispatch = 1'b0;
    helper_dispatch = 1'b0;

    case (state)
      S_FETCH: begin
        fetch_req = 1'b1;
      end

      S_ISSUE: begin
        if (!insn.illegal && !ext_fault && !unsupported_now) begin
          case (insn.opcode)
            OP_CONFIG_TILE:
              tile_we = 1'b1;

            OP_CONFIG_ATTN:
              attn_we = config_attn_valid_now;

            OP_SET_SCALE:
              scale_we = 1'b1;

            OP_SET_ADDR_LO:
              addr_lo_we = 1'b1;

            OP_SET_ADDR_HI:
              addr_hi_we = 1'b1;

            OP_LOAD, OP_STORE:
              dma_dispatch = dma_ready_now;

            OP_MATMUL:
              sys_dispatch = tile_valid && sys_ready_now;

            OP_BUF_COPY:
              helper_dispatch = helper_ready_now;

            OP_REQUANT, OP_REQUANT_PC, OP_SCALE_MUL, OP_VADD, OP_DEQUANT_ADD:
              helper_dispatch = tile_valid && helper_ready_now;

            OP_VADD_FP32, OP_LAYERNORM_FP32, OP_GELU_FP32,
            OP_DEQUANT_ACCUM_FP32, OP_QUANT_FP32_INT8,
            OP_DEQUANT_ACCUM_FP32_SCALED, OP_MAX_ABS_REDUCE_FP32:
              sfu_dispatch = tile_valid && sfu_ready_now;

            OP_MASKED_SOFTMAX_FP32:
              sfu_dispatch = masked_attn_valid_now && sfu_ready_now;

            default: ;
          endcase
        end
      end

      S_HALT:
        done = 1'b1;

      S_FAULT:
        fault = 1'b1;

      default: ;
    endcase
  end

  // The program runner samples these wait-cause bits to attribute SYNC stalls
  // to specific asynchronous engines.
  assign obs_sync_wait_dma = (state == S_SYNC_WAIT) &&
                             sync_mask_q[SYNC_DMA_BIT] && dma_busy;
  assign obs_sync_wait_sys = (state == S_SYNC_WAIT) &&
                             sync_mask_q[SYNC_SYS_BIT] && sys_busy;
  assign obs_sync_wait_sfu = (state == S_SYNC_WAIT) &&
                             sync_mask_q[SYNC_SFU_BIT] && sfu_busy;

endmodule

`endif // CONTROL_UNIT_SV
