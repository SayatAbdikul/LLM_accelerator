// TACCEL simulation-only assertion checker.
//
// This file is NOT part of the synthesizable design: it must stay out of
// rtl/common/filelists/core.f. The Verilator benches add it to the source list
// and pass `--assert`; the `bind` at the bottom attaches one checker instance
// to taccel_top (hierarchy: TOP.taccel_top.u_taccel_sva).
//
// What a failure looks like (Verilator --assert):
//   [0] %Error: taccel_sva.sv:<line>: Assertion failed in
//       TOP.taccel_top.u_taccel_sva.<label>: SVA <group> cyc=<n> ...
//   %Error: taccel_sva.sv:<line>: Verilog $stop
// and the process ends with a non-zero status. Bench time never advances
// (always "[0]"), so every message carries `cyc` = clock cycles since the last
// reset release.
//
// Conventions:
//   * Every assertion is clocked on posedge clk and sees the values that were
//     settled BEFORE that edge (the same values the design's flops capture).
//   * `disable iff (!sva_en_q)`: sva_en_q is a flop that is cleared by the
//     asynchronous reset and set one clock after it is released, so `$past`,
//     `$stable` and `|=>` never look across a reset. It powers up as 0, so
//     nothing is checked before the first reset even when the simulator
//     randomizes all other state (`--x-initial unique` with
//     +verilator+rand+reset+2). (Using rst_n directly in `disable iff` trips
//     SYNCASYNCNET on Verilator 5.037.)
//   * Multi-cycle history lives in small helper registers, not in sequences.
//   * A property whose consequent is checked on the NEXT clock (`|=>`, $past,
//     $stable) is only evaluated if the bench clocks once more. Benches that
//     stop on the first cycle in which done/fault is visible never evaluate the
//     post-terminal ("sticky") checks; see the cover points at the bottom.
//
// One check is a PROGRAM contract, not an RTL invariant (the RTL does not
// enforce it, the toolchain is expected to): a_scale_write_conflict. It is
// labelled below.
//
// Self-test: in a build with +define+TACCEL_SVA_SELFTEST, running the bench
// with +sva_selftest must stop it on a_selftest_canary. That proves the binary
// has assertions compiled in and switched on. The hook is off by default
// because reading a plusarg aborts any bench whose C++ main never hands its
// arguments to the simulator (run_program.cpp is one).

`ifndef TACCEL_SVA_SV
`define TACCEL_SVA_SV

`include "taccel_pkg.sv"

// Failure actions. The label and hierarchy are printed by the simulator; the
// text adds the cycle number and the signals needed to triage the group.
`define TACCEL_SVA_AXI_MSG \
  $error("SVA axi cyc=%0d ar{v=%b r=%b dma=%b addr=%h len=%0d} r{v=%b r=%b last=%b act=%b} aw{v=%b r=%b addr=%h len=%0d} w{v=%b r=%b last=%b beat=%0d/%0d act=%b wdone=%b} b{v=%b r=%b} win=[%h,%h)", \
         cyc_q, m_axi_ar_valid, m_axi_ar_ready, ar_is_dma, m_axi_ar_addr, m_axi_ar_len, \
         m_axi_r_valid, m_axi_r_ready, m_axi_r_last, rd_active_q, \
         m_axi_aw_valid, m_axi_aw_ready, m_axi_aw_addr, m_axi_aw_len, \
         m_axi_w_valid, m_axi_w_ready, m_axi_w_last, wr_beat_q, wr_len_q, wr_active_q, wr_wdone_q, \
         m_axi_b_valid, m_axi_b_ready, dma_win_lo_q, dma_win_hi_q)

`define TACCEL_SVA_SRAM_MSG \
  $error("SVA sram cyc=%0d A{en=%b we=%b buf=%0d row=%0d req(helper,sfu,dma)=%b%b%b fault=%b} S{en=%b we=%b buf=%0d row=%0d fault=%b coll=%b} B{en=%b buf=%0d row=%0d req(helper,sfu,sys)=%b%b%b fault=%b} W{en=%b row=%0d fault=%b} sys_fault{now=%b latched=%b} ext_fault=%b", \
         cyc_q, sram_a_en, sram_a_we, sram_a_buf, sram_a_row, helper_sram_a_en, sfu_sram_a_en, dma_sram_en, sram_a_fault, \
         sys_sram_a_en, sys_sram_a_we, sys_sram_a_buf, sys_sram_a_row, sram_s_fault, sram_s_collision, \
         sram_b_en, sram_b_buf, sram_b_row, helper_sram_b_en, sfu_sram_b_en, sys_sram_b_en, sram_b_fault, \
         sys_sram_w_en, sys_sram_w_row, sram_w_fault, sys_sram_fault_now, sys_sram_fault_latched, ext_fault_w)

`define TACCEL_SVA_CTRL_MSG \
  $error("SVA ctrl cyc=%0d state=%0d done=%b fault=%b code=%0d ext_fault=%b ext_code=%0d opcode=%h illegal=%b dispatch(dma,sys,sfu,helper)=%b%b%b%b busy(dma,sys,sfu,helper)=%b%b%b%b retire{pulse=%b op=%h} regwr(scale,addr_lo,addr_hi,tile,attn,sfu_scale)=%b%b%b%b%b%b", \
         cyc_q, ctrl_state, done, fault, fault_code, ext_fault_w, ext_fault_code_w, insn_opcode, insn_illegal, \
         dma_dispatch, sys_dispatch, sfu_dispatch, helper_dispatch, dma_busy, sys_busy, sfu_busy, helper_busy, \
         obs_retire_pulse_w, obs_retire_opcode_w, scale_we, addr_lo_we, addr_hi_we, tile_we, attn_we, sfu_scale_we_w)

module taccel_sva
  import taccel_pkg::*;
#(
  parameter int DRAM_SIZE       = 1 << 24,
  parameter bit SYS_DMA_OVERLAP = 1'b1
)
(
  input logic                   clk,
  input logic                   rst_n,

  // --- AXI4 master pins of taccel_top ---
  input logic [AXI_ADDR_W-1:0]  m_axi_ar_addr,
  input logic                   m_axi_ar_valid,
  input logic [7:0]             m_axi_ar_len,
  input logic [2:0]             m_axi_ar_size,
  input logic [1:0]             m_axi_ar_burst,
  input logic                   m_axi_ar_ready,
  input logic                   m_axi_r_valid,
  input logic                   m_axi_r_last,
  input logic                   m_axi_r_ready,
  input logic [AXI_ADDR_W-1:0]  m_axi_aw_addr,
  input logic [7:0]             m_axi_aw_len,
  input logic [2:0]             m_axi_aw_size,
  input logic [1:0]             m_axi_aw_burst,
  input logic                   m_axi_aw_valid,
  input logic                   m_axi_aw_ready,
  input logic [AXI_DATA_W-1:0]  m_axi_w_data,
  input logic [15:0]            m_axi_w_strb,
  input logic                   m_axi_w_valid,
  input logic                   m_axi_w_last,
  input logic                   m_axi_w_ready,
  input logic                   m_axi_b_valid,
  input logic                   m_axi_b_ready,
  input logic                   ar_is_dma,          // AR arbiter: this AR belongs to the DMA

  // --- DMA dispatch operands (define the DRAM window of the transfer) ---
  input logic [55:0]            dma_base_addr,
  input logic [15:0]            dma_dram_off,
  input logic [15:0]            dma_xfer_len,
  input logic [1:0]             dma_buf,
  input logic [15:0]            dma_sram_off,
  input logic                   dma_transpose,
  input logic [16:0]            key_begin_q,
  input logic [16:0]            key_end_q,

  // --- Control ---
  input logic                   done,
  input logic                   fault,
  input logic [3:0]             fault_code,
  input logic [2:0]             ctrl_state,         // control_unit.state
  input logic [4:0]             insn_opcode,
  input logic                   insn_illegal,
  input logic                   fetch_req,
  input logic                   ext_fault_w,
  input logic [3:0]             ext_fault_code_w,
  input logic                   dma_dispatch,
  input logic                   sys_dispatch,
  input logic                   sfu_dispatch,
  input logic                   helper_dispatch,
  input logic                   dma_busy,
  input logic                   sys_busy,
  input logic                   gemv_busy,
  input logic                   array_busy,
  input logic                   insn_gemv,
  input logic                   stream_start,
  input logic                   stream_busy,
  input logic                   stream_beat,
  input logic                   sfu_busy,
  input logic                   helper_busy,
  input logic                   scale_we,
  input logic                   addr_lo_we,
  input logic                   addr_hi_we,
  input logic                   tile_we,
  input logic                   attn_we,
  input logic                   sfu_scale_we_w,
  input logic                   obs_retire_pulse_w,
  input logic [4:0]             obs_retire_opcode_w,

  // --- SRAM ports ---
  input logic                   sram_a_en,          // shared Port A after the helper>sfu>dma mux
  input logic                   sram_a_we,
  input logic [1:0]             sram_a_buf,
  input logic [15:0]            sram_a_row,
  input logic                   sram_a_fault,
  input logic                   helper_sram_a_en,
  input logic                   sfu_sram_a_en,
  input logic                   dma_sram_en,
  input logic                   sys_sram_a_en,      // Port S (systolic-dedicated)
  input logic                   sys_sram_a_we,
  input logic [1:0]             sys_sram_a_buf,
  input logic [15:0]            sys_sram_a_row,
  input logic                   sram_s_fault,
  input logic                   sram_s_collision,
  input logic                   sram_b_en,          // shared Port B after the helper>sfu>sys mux
  input logic [1:0]             sram_b_buf,
  input logic [15:0]            sram_b_row,
  input logic                   sram_b_fault,
  input logic                   helper_sram_b_en,
  input logic                   sfu_sram_b_en,
  input logic                   sys_sram_b_en,
  input logic                   sys_sram_w_en,      // Port W (WBUF-dedicated read)
  input logic [15:0]            sys_sram_w_row,
  input logic                   sram_w_fault,
  input logic                   sys_sram_fault_now,
  input logic                   sys_sram_fault_latched
);

  // control_unit.state encoding (state_t is local to control_unit). The
  // a_ctrl_outputs_match_state check below fails at once if it is renumbered.
  localparam logic [2:0] CS_IDLE      = 3'd0;
  localparam logic [2:0] CS_FETCH     = 3'd1;
  localparam logic [2:0] CS_ISSUE     = 3'd2;
  localparam logic [2:0] CS_SYNC_WAIT = 3'd3;
  localparam logic [2:0] CS_DISP_WAIT = 3'd4;
  localparam logic [2:0] CS_HALT      = 3'd5;
  localparam logic [2:0] CS_FAULT     = 3'd6;

  // =========================================================================
  // Bookkeeping shared by all checks
  // =========================================================================
  logic        sva_en_q;   // 1 from the second clock after reset release
  logic [31:0] cyc_q;      // clock cycles since reset release (for messages)

  // The checks must stay off until a reset has been clocked in, also when the
  // simulator starts every register with a random value (x-init runs), so
  // sva_en_q has an explicit power-up value. It is a plain `always` because a
  // variable written by an always_ff may not have a second writer.
  initial sva_en_q = 1'b0;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) sva_en_q <= 1'b0;
    else        sva_en_q <= 1'b1;
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) cyc_q <= 32'd0;
    else        cyc_q <= cyc_q + 32'd1;
  end

  // =========================================================================
  // Group 1: AXI4 master protocol
  // =========================================================================

  // One past the last byte a burst can touch (16-byte beats, INCR), 57 bits.
  function automatic logic [AXI_ADDR_W:0] burst_end(
    input logic [AXI_ADDR_W-1:0] addr,
    input logic [7:0]            len
  );
    burst_end = {1'b0, addr} + {44'h0, ({1'b0, len} + 9'd1), 4'h0};
  endfunction

  // A burst of len+1 16-byte beats starting in 16-byte slot addr[11:4] of its
  // 4 KiB page leaves the page iff slot + len > 255 (true for unaligned
  // start addresses as well).
  function automatic logic crosses_4k(
    input logic [AXI_ADDR_W-1:0] addr,
    input logic [7:0]            len
  );
    crosses_4k = (({1'b0, addr[11:4]} + {1'b0, len}) > 9'd255);
  endfunction

  // The properties below read these nets and never call a function themselves.
  // In a coverage build a function call carries a counter update, and the
  // simulator (seen with release 5.055) then rejects the call inside a sampled
  // property expression with a SIDEEFFECT warning.
  // (No comment in this file may start with the simulator's name: such a
  // comment is parsed as a tool directive and stops the build.)
  logic [AXI_ADDR_W:0] ar_end_w, aw_end_w;      // one past the last byte of the AR / AW burst
  logic                ar_cross_4k_w, aw_cross_4k_w;
  assign ar_end_w      = burst_end(m_axi_ar_addr, m_axi_ar_len);
  assign aw_end_w      = burst_end(m_axi_aw_addr, m_axi_aw_len);
  assign ar_cross_4k_w = crosses_4k(m_axi_ar_addr, m_axi_ar_len);
  assign aw_cross_4k_w = crosses_4k(m_axi_aw_addr, m_axi_aw_len);

  // Independent trackers of the outstanding read / write burst.
  logic       rd_active_q;   // AR accepted, RLAST beat not yet accepted
  logic       wr_active_q;   // AW accepted, B not yet accepted
  logic       wr_wdone_q;    // WLAST beat of the open burst accepted
  logic [7:0] wr_len_q;      // AWLEN of the open burst
  logic [8:0] wr_beat_q;     // W beats accepted so far in the open burst

  // DRAM window [lo, hi) of the most recently dispatched LOAD/STORE.
  logic [AXI_ADDR_W:0] dma_win_lo_w, dma_win_hi_w;
  logic [AXI_ADDR_W:0] dma_win_lo_q, dma_win_hi_q;
  assign dma_win_lo_w = {1'b0, dma_base_addr} + {37'h0, dma_dram_off, 4'h0};
  assign dma_win_hi_w = dma_win_lo_w + {37'h0, dma_xfer_len, 4'h0};

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      rd_active_q  <= 1'b0;
      wr_active_q  <= 1'b0;
      wr_wdone_q   <= 1'b0;
      wr_len_q     <= 8'h0;
      wr_beat_q    <= 9'h0;
      dma_win_lo_q <= '0;
      dma_win_hi_q <= '0;
    end else begin
      if (m_axi_ar_valid && m_axi_ar_ready)
        rd_active_q <= 1'b1;
      if (rd_active_q && m_axi_r_valid && m_axi_r_ready && m_axi_r_last)
        rd_active_q <= 1'b0;

      if (m_axi_aw_valid && m_axi_aw_ready) begin
        wr_active_q <= 1'b1;
        wr_wdone_q  <= 1'b0;
        wr_len_q    <= m_axi_aw_len;
        wr_beat_q   <= 9'h0;
      end
      if (m_axi_w_valid && m_axi_w_ready) begin
        wr_beat_q <= wr_beat_q + 9'd1;
        if (m_axi_w_last)
          wr_wdone_q <= 1'b1;
      end
      if (m_axi_b_valid && m_axi_b_ready)
        wr_active_q <= 1'b0;

      if (dma_dispatch || stream_start) begin
        dma_win_lo_q <= dma_win_lo_w;
        dma_win_hi_q <= dma_win_hi_w;
      end
    end
  end

  // AXI4 A3.2.1: once ARVALID is asserted it must stay asserted until ARREADY.
  a_ar_valid_held: assert property (@(posedge clk) disable iff (!sva_en_q)
      (m_axi_ar_valid && !m_axi_ar_ready) |=> m_axi_ar_valid)
    else `TACCEL_SVA_AXI_MSG;

  // AXI4 A3.2.1: the AR payload must not change while ARVALID waits for ARREADY.
  a_ar_payload_stable: assert property (@(posedge clk) disable iff (!sva_en_q)
      (m_axi_ar_valid && !m_axi_ar_ready)
      |=> $stable({m_axi_ar_addr, m_axi_ar_len, m_axi_ar_size, m_axi_ar_burst}))
    else `TACCEL_SVA_AXI_MSG;

  // AXI4 A3.2.1: once AWVALID is asserted it must stay asserted until AWREADY.
  a_aw_valid_held: assert property (@(posedge clk) disable iff (!sva_en_q)
      (m_axi_aw_valid && !m_axi_aw_ready) |=> m_axi_aw_valid)
    else `TACCEL_SVA_AXI_MSG;

  // AXI4 A3.2.1: the AW payload must not change while AWVALID waits for AWREADY.
  a_aw_payload_stable: assert property (@(posedge clk) disable iff (!sva_en_q)
      (m_axi_aw_valid && !m_axi_aw_ready)
      |=> $stable({m_axi_aw_addr, m_axi_aw_len, m_axi_aw_size, m_axi_aw_burst}))
    else `TACCEL_SVA_AXI_MSG;

  // AXI4 A3.2.1: once WVALID is asserted it must stay asserted until WREADY.
  a_w_valid_held: assert property (@(posedge clk) disable iff (!sva_en_q)
      (m_axi_w_valid && !m_axi_w_ready) |=> m_axi_w_valid)
    else `TACCEL_SVA_AXI_MSG;

  // AXI4 A3.2.1: WDATA/WSTRB/WLAST must not change while WVALID waits for WREADY.
  a_w_payload_stable: assert property (@(posedge clk) disable iff (!sva_en_q)
      (m_axi_w_valid && !m_axi_w_ready)
      |=> $stable({m_axi_w_data, m_axi_w_strb, m_axi_w_last}))
    else `TACCEL_SVA_AXI_MSG;

  // AXI4 A3.4.1: a read burst must not cross a 4 KiB address boundary.
  a_ar_no_4k_cross: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_ar_valid |-> !ar_cross_4k_w)
    else `TACCEL_SVA_AXI_MSG;

  // AXI4 A3.4.1: a write burst must not cross a 4 KiB address boundary.
  a_aw_no_4k_cross: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_aw_valid |-> !aw_cross_4k_w)
    else `TACCEL_SVA_AXI_MSG;

  // Core contract: every read burst is INCR with full 16-byte beats (ARSIZE=4).
  a_ar_size_burst_legal: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_ar_valid |-> ((m_axi_ar_size == 3'b100) && (m_axi_ar_burst == 2'b01)))
    else `TACCEL_SVA_AXI_MSG;

  // Core contract: every write burst is INCR with full 16-byte beats (AWSIZE=4).
  a_aw_size_burst_legal: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_aw_valid |-> ((m_axi_aw_size == 3'b100) && (m_axi_aw_burst == 2'b01)))
    else `TACCEL_SVA_AXI_MSG;

  // Core contract: write beats are always full width (all 16 strobes set).
  a_w_strb_full: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_w_valid |-> (m_axi_w_strb == 16'hFFFF))
    else `TACCEL_SVA_AXI_MSG;

  // AXI4 A3.4.1: WLAST is asserted on exactly the final (AWLEN+1-th) W beat.
  a_wlast_on_final_beat: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_w_valid |-> (m_axi_w_last == (wr_beat_q == {1'b0, wr_len_q})))
    else `TACCEL_SVA_AXI_MSG;

  // DMA store ordering: W beats are only driven for an accepted AW whose
  // WLAST beat has not been accepted yet (no early, orphan or surplus beats).
  a_w_only_inside_burst: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_w_valid |-> (wr_active_q && !wr_wdone_q))
    else `TACCEL_SVA_AXI_MSG;

  // Single-outstanding write: no new AW until the previous burst's B is accepted.
  a_aw_single_outstanding: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_aw_valid |-> !wr_active_q)
    else `TACCEL_SVA_AXI_MSG;

  // BREADY is only raised once the WLAST beat of the open burst was accepted.
  a_bready_after_wlast: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_b_ready |-> (wr_active_q && wr_wdone_q))
    else `TACCEL_SVA_AXI_MSG;

  // Single-outstanding read (fetch and DMA share one read port): no new AR
  // until the RLAST beat of the previous read burst was accepted.
  a_ar_single_outstanding: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_ar_valid |-> !rd_active_q)
    else `TACCEL_SVA_AXI_MSG;

  // RREADY is only raised while a read burst is outstanding.
  a_rready_only_when_reading: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_r_ready |-> rd_active_q)
    else `TACCEL_SVA_AXI_MSG;

  // Instruction fetches are single-beat reads.
  a_fetch_ar_single_beat: assert property (@(posedge clk) disable iff (!sva_en_q)
      (m_axi_ar_valid && !ar_is_dma) |-> (m_axi_ar_len == 8'h00))
    else `TACCEL_SVA_AXI_MSG;

  // The DMA never reads DRAM at or beyond DRAM_SIZE (FAULT_DRAM_OOB instead).
  a_dma_ar_inside_dram: assert property (@(posedge clk) disable iff (!sva_en_q)
      (m_axi_ar_valid && ar_is_dma)
      |-> (ar_end_w <= 57'(DRAM_SIZE)))
    else `TACCEL_SVA_AXI_MSG;

  // The DMA never writes DRAM at or beyond DRAM_SIZE (FAULT_DRAM_OOB instead).
  a_aw_inside_dram: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_aw_valid |-> (aw_end_w <= 57'(DRAM_SIZE)))
    else `TACCEL_SVA_AXI_MSG;

  // A LOAD only reads DRAM bytes inside [base + 16*dram_off, + 16*xfer_len),
  // the range the instruction names and the DMA validated at dispatch.
  a_dma_ar_inside_window: assert property (@(posedge clk) disable iff (!sva_en_q)
      (m_axi_ar_valid && ar_is_dma)
      |-> (({1'b0, m_axi_ar_addr} >= dma_win_lo_q) &&
           (ar_end_w <= dma_win_hi_q)))
    else `TACCEL_SVA_AXI_MSG;

  // A STORE only writes DRAM bytes inside [base + 16*dram_off, + 16*xfer_len).
  a_aw_inside_window: assert property (@(posedge clk) disable iff (!sva_en_q)
      m_axi_aw_valid
      |-> (({1'b0, m_axi_aw_addr} >= dma_win_lo_q) &&
           (aw_end_w <= dma_win_hi_q)))
    else `TACCEL_SVA_AXI_MSG;

  // =========================================================================
  // Group 2: SRAM port sharing and bounds
  // =========================================================================

  // Bounds rule from taccel_pkg (re-derived here, not taken from the
  // subsystem's own fault outputs): reserved buffer id or row >= buffer rows.
  function automatic logic row_oob(
    input logic [1:0]  bid,
    input logic [15:0] row
  );
    case (bid)
      BUF_ABUF:  row_oob = (row >= 16'(ABUF_ROWS));
      BUF_WBUF:  row_oob = (row >= 16'(WBUF_ROWS));
      BUF_ACCUM: row_oob = (row >= 16'(ACCUM_ROWS));
      default:   row_oob = 1'b1;
    endcase
  endfunction

  logic sram_a_oob_w;       // the shared Port A address is out of range this cycle
  logic sram_b_oob_w;       // the shared Port B address is out of range this cycle
  logic sram_collision_w;   // Port A and Port S address the same buffer this cycle
  logic sys_oob_w;          // a systolic-owned access is out of range this cycle
  assign sram_a_oob_w = sram_a_en && row_oob(sram_a_buf, sram_a_row);
  assign sram_b_oob_w = sram_b_en && row_oob(sram_b_buf, sram_b_row);
  assign sram_collision_w = sram_a_en && sys_sram_a_en && (sram_a_buf == sys_sram_a_buf);
  assign sys_oob_w =
      (sys_sram_a_en && row_oob(sys_sram_a_buf, sys_sram_a_row)) ||
      (sys_sram_w_en && (sys_sram_w_row >= 16'(WBUF_ROWS))) ||
      (sys_sram_b_en && !helper_sram_b_en && !sfu_sram_b_en &&
       row_oob(sram_b_buf, sram_b_row));

  // Same-cycle Port A + Port S access to the same buffer cannot be served (one
  // physical port): it must raise the collision fault in that very cycle.
  a_sram_collision_faults: assert property (@(posedge clk) disable iff (!sva_en_q)
      sram_collision_w |-> (sram_s_collision && sys_sram_fault_now && ext_fault_w))
    else `TACCEL_SVA_SRAM_MSG;

  // An out-of-range systolic access (Port S, Port W, or its Port B read) must
  // raise the systolic SRAM fault in the same cycle; the systolic FSM itself
  // has no fault input and marches on.
  a_sys_oob_faults: assert property (@(posedge clk) disable iff (!sva_en_q)
      sys_oob_w |-> (sys_sram_fault_now && ext_fault_w))
    else `TACCEL_SVA_SRAM_MSG;

  // The systolic SRAM fault is sticky: once raised it stays latched until reset.
  a_sys_fault_sticky: assert property (@(posedge clk) disable iff (!sva_en_q)
      (sys_sram_fault_now || sys_sram_fault_latched) |=> sys_sram_fault_latched)
    else `TACCEL_SVA_SRAM_MSG;

  // The subsystem flags every out-of-range Port A address (and drops the access).
  a_sram_a_oob_flagged: assert property (@(posedge clk) disable iff (!sva_en_q)
      sram_a_oob_w |-> sram_a_fault)
    else `TACCEL_SVA_SRAM_MSG;

  // The subsystem flags every out-of-range Port B address (and drops the access).
  a_sram_b_oob_flagged: assert property (@(posedge clk) disable iff (!sva_en_q)
      sram_b_oob_w |-> sram_b_fault)
    else `TACCEL_SVA_SRAM_MSG;

  // No out-of-range Port A access without a fault: the owning engine (helper,
  // SFU or DMA) must report a fault by the next cycle.
  a_sram_a_oob_faults: assert property (@(posedge clk) disable iff (!sva_en_q)
      sram_a_oob_w |=> ext_fault_w)
    else `TACCEL_SVA_SRAM_MSG;

  // No out-of-range Port B access without a fault: the owning engine (helper,
  // SFU or systolic) must report a fault by the next cycle.
  a_sram_b_oob_faults: assert property (@(posedge clk) disable iff (!sva_en_q)
      sram_b_oob_w |=> ext_fault_w)
    else `TACCEL_SVA_SRAM_MSG;

  // The shared Port A mux is fixed priority with no backpressure, so two
  // requesters in one cycle would silently drop the loser's access.
  a_sram_a_one_requester: assert property (@(posedge clk) disable iff (!sva_en_q)
      $onehot0({helper_sram_a_en, sfu_sram_a_en, dma_sram_en}))
    else `TACCEL_SVA_SRAM_MSG;

  // The shared Port B mux is fixed priority with no backpressure as well.
  a_sram_b_one_requester: assert property (@(posedge clk) disable iff (!sva_en_q)
      $onehot0({helper_sram_b_en, sfu_sram_b_en, sys_sram_b_en}))
    else `TACCEL_SVA_SRAM_MSG;

  // Port W and a shared-Port-B read of WBUF both use WBUF's physical port B;
  // sram_subsystem assumes they are mutually exclusive (W silently wins).
  // The one way to break it was a MATMUL with src1 and src2 both in WBUF and
  // more than one K tile (the next src1 K tile is prefetched on Port B while
  // src2 streams on Port W); control_unit now rejects that MATMUL before
  // dispatch (FAULT_UNSUPPORTED_OP), so this must hold for every program.
  a_wbuf_portb_exclusive: assert property (@(posedge clk) disable iff (!sva_en_q)
      !(sys_sram_w_en && sram_b_en && (sram_b_buf == BUF_WBUF)))
    else `TACCEL_SVA_SRAM_MSG;

  // MATMUL buffer rule as seen at the SRAM ports, independent of the check in
  // control_unit that enforces it: the systolic engine writes its result only
  // to ACCUM, and it never reads src1 (shared Port B) from ACCUM. (src2 has
  // no such check: a Port S read of ACCUM is also the accumulate
  // read-modify-write of the destination.)
  a_sys_writes_only_accum: assert property (@(posedge clk) disable iff (!sva_en_q)
      (sys_sram_a_en && sys_sram_a_we) |-> (sys_sram_a_buf == BUF_ACCUM))
    else `TACCEL_SVA_SRAM_MSG;

  a_sys_src1_not_accum: assert property (@(posedge clk) disable iff (!sva_en_q)
      (sys_sram_b_en && !helper_sram_b_en && !sfu_sram_b_en) |-> (sram_b_buf != BUF_ACCUM))
    else `TACCEL_SVA_SRAM_MSG;

  // =========================================================================
  // Group 3: control, faults and engine scheduling
  // =========================================================================
  logic any_dispatch_w, any_busy_w, any_regwrite_w, ctrl_running_w;
  logic retire_dma_w, retire_sys_w, retire_sfu_w;

  assign any_dispatch_w = dma_dispatch || sys_dispatch || sfu_dispatch || helper_dispatch;
  assign any_busy_w     = dma_busy || sys_busy || sfu_busy || helper_busy;
  assign any_regwrite_w = scale_we || addr_lo_we || addr_hi_we || tile_we || attn_we;
  assign ctrl_running_w = (ctrl_state == CS_FETCH) || (ctrl_state == CS_ISSUE) ||
                          (ctrl_state == CS_SYNC_WAIT) || (ctrl_state == CS_DISP_WAIT);

  assign retire_dma_w = obs_retire_pulse_w &&
                        ((obs_retire_opcode_w == 5'(OP_LOAD)) ||
                         (obs_retire_opcode_w == 5'(OP_STORE)));
  assign retire_sys_w = obs_retire_pulse_w && (obs_retire_opcode_w == 5'(OP_MATMUL));
  assign retire_sfu_w = obs_retire_pulse_w &&
                        ((obs_retire_opcode_w == 5'(OP_DEQUANT_ACCUM_FP32)) ||
                         (obs_retire_opcode_w == 5'(OP_QUANT_FP32_INT8)) ||
                         (obs_retire_opcode_w == 5'(OP_VADD_FP32)) ||
                         (obs_retire_opcode_w == 5'(OP_LAYERNORM_FP32)) ||
                         (obs_retire_opcode_w == 5'(OP_GELU_FP32)) ||
                         (obs_retire_opcode_w == 5'(OP_MASKED_SOFTMAX_FP32)) ||
                         (obs_retire_opcode_w == 5'(OP_DEQUANT_ACCUM_FP32_SCALED)) ||
                         (obs_retire_opcode_w == 5'(OP_MAX_ABS_REDUCE_FP32)));

  // The control FSM never enters the unused state encoding.
  a_ctrl_state_legal: assert property (@(posedge clk) disable iff (!sva_en_q)
      ctrl_state != 3'd7)
    else `TACCEL_SVA_CTRL_MSG;

  // done / fault / fetch_req are pure functions of the FSM state (HALT, FAULT,
  // FETCH); also pins the state encoding this checker relies on.
  a_ctrl_outputs_match_state: assert property (@(posedge clk) disable iff (!sva_en_q)
      (done == (ctrl_state == CS_HALT)) && (fault == (ctrl_state == CS_FAULT)) &&
      (fetch_req == (ctrl_state == CS_FETCH)))
    else `TACCEL_SVA_CTRL_MSG;

  // A fault is terminal: once raised it stays raised until reset.
  a_fault_sticky: assert property (@(posedge clk) disable iff (!sva_en_q)
      fault |=> fault)
    else `TACCEL_SVA_CTRL_MSG;

  // HALT is terminal: done stays raised until reset.
  a_done_sticky: assert property (@(posedge clk) disable iff (!sva_en_q)
      done |=> done)
    else `TACCEL_SVA_CTRL_MSG;

  // The fault code does not change after the first fault.
  a_fault_code_stable: assert property (@(posedge clk) disable iff (!sva_en_q)
      fault |=> $stable(fault_code))
    else `TACCEL_SVA_CTRL_MSG;

  // fault_code is FAULT_NONE exactly while no fault is raised.
  a_fault_code_iff_fault: assert property (@(posedge clk) disable iff (!sva_en_q)
      fault == (fault_code != 4'(FAULT_NONE)))
    else `TACCEL_SVA_CTRL_MSG;

  // No instruction is dispatched, fetched or written to the register file
  // while the core is faulted or halted.
  a_quiet_when_terminal: assert property (@(posedge clk) disable iff (!sva_en_q)
      (fault || done) |-> (!any_dispatch_w && !any_regwrite_w && !fetch_req))
    else `TACCEL_SVA_CTRL_MSG;

  // Instructions take effect only in the ISSUE state.
  a_effects_only_in_issue: assert property (@(posedge clk) disable iff (!sva_en_q)
      (ctrl_state != CS_ISSUE) |-> (!any_dispatch_w && !any_regwrite_w))
    else `TACCEL_SVA_CTRL_MSG;

  // A pending engine/fetch fault blocks the instruction in ISSUE: nothing is
  // dispatched or written in a cycle in which ext_fault is raised.
  a_ext_fault_blocks_issue: assert property (@(posedge clk) disable iff (!sva_en_q)
      ext_fault_w |-> (!any_dispatch_w && !any_regwrite_w))
    else `TACCEL_SVA_CTRL_MSG;

  // A fault raised by fetch or an engine while a program is running becomes the
  // architectural fault on the next clock, with that source's fault code.
  a_ext_fault_taken: assert property (@(posedge clk) disable iff (!sva_en_q)
      (ext_fault_w && ctrl_running_w)
      |=> (fault && (fault_code == $past(ext_fault_code_w))))
    else `TACCEL_SVA_CTRL_MSG;

  // A fault source always carries a non-zero fault code.
  a_ext_fault_has_code: assert property (@(posedge clk) disable iff (!sva_en_q)
      ext_fault_w |-> (ext_fault_code_w != 4'(FAULT_NONE)))
    else `TACCEL_SVA_CTRL_MSG;

  // At most one engine is dispatched per cycle.
  a_dispatch_onehot: assert property (@(posedge clk) disable iff (!sva_en_q)
      $onehot0({dma_dispatch, sys_dispatch, sfu_dispatch, helper_dispatch}))
    else `TACCEL_SVA_CTRL_MSG;

  // An engine is never dispatched while it is busy (the DMA and the systolic
  // controller silently drop a dispatch pulse that arrives while active).
  a_dispatch_to_idle_engine: assert property (@(posedge clk) disable iff (!sva_en_q)
      !(dma_dispatch && dma_busy) && !(sys_dispatch && sys_busy) &&
      !(sfu_dispatch && sfu_busy) && !(helper_dispatch && helper_busy))
    else `TACCEL_SVA_CTRL_MSG;

  // Forbidden overlap: the blocking helper runs alone (it owns SRAM ports A/B
  // ahead of everybody and has no arbitration against the other engines).
  a_helper_runs_alone: assert property (@(posedge clk) disable iff (!sva_en_q)
      helper_busy |-> !(dma_busy || sys_busy || sfu_busy))
    else `TACCEL_SVA_CTRL_MSG;

  // Forbidden overlap: the SFU runs alone; in particular at most one of the
  // helper engine and the SFU is busy.
  a_sfu_runs_alone: assert property (@(posedge clk) disable iff (!sva_en_q)
      sfu_busy |-> !(dma_busy || sys_busy || helper_busy))
    else `TACCEL_SVA_CTRL_MSG;

  // Both datapaths share the systolic slot. A vector must acquire it
  // with DMA idle. Only a subsequent disjoint WBUF load can overlap.
  a_gemv_exclusive: assert property (@(posedge clk) disable iff (!sva_en_q)
      gemv_busy |-> (sys_busy && !array_busy))
    else `TACCEL_SVA_CTRL_MSG;

  a_gemv_launch: assert property (@(posedge clk) disable iff (!sva_en_q)
      sys_dispatch && insn_gemv |-> !dma_busy && !dma_dispatch)
    else `TACCEL_SVA_CTRL_MSG;

  // Check both the requested transfer and the actual SRAM access. Bound
  // every vector read by the same span used to exclude DMA writes.
  logic [16:0] dma_end;
  assign dma_end = {1'b0, dma_sram_off} + {1'b0, dma_xfer_len};
  a_key_prefetch: assert property (@(posedge clk) disable iff (!sva_en_q)
      gemv_busy && dma_dispatch |-> SYS_DMA_OVERLAP && (insn_opcode == OP_LOAD) &&
      (dma_buf == BUF_WBUF) && !dma_transpose && (dma_xfer_len != 0) &&
      (dma_end <= 17'(WBUF_ROWS)) &&
      (dma_end <= key_begin_q || {1'b0, dma_sram_off} >= key_end_q))
    else `TACCEL_SVA_CTRL_MSG;

  a_vector_key_read: assert property (@(posedge clk) disable iff (!sva_en_q)
      gemv_busy && sys_sram_w_en |-> ({1'b0, sys_sram_w_row} >= key_begin_q &&
                                     {1'b0, sys_sram_w_row} < key_end_q))
    else `TACCEL_SVA_CTRL_MSG;

  a_key_prefetch_write: assert property (@(posedge clk) disable iff (!sva_en_q)
      gemv_busy && dma_sram_en |-> SYS_DMA_OVERLAP && sram_a_en && sram_a_we &&
      (sram_a_buf == BUF_WBUF) &&
      ({1'b0, sram_a_row} < key_begin_q || {1'b0, sram_a_row} >= key_end_q))
    else `TACCEL_SVA_CTRL_MSG;

  // One fused MATMUL owns both resources. DMA bypasses Port A. Only
  // the result drain writes Port A, and the stream never reads Port W.
  a_stream_launch: assert property (@(posedge clk) disable iff (!sva_en_q)
      stream_start |-> sys_dispatch && !dma_dispatch && !any_busy_w &&
                       dma_xfer_len != 0 && dma_base_addr[3:0] == 0)
    else `TACCEL_SVA_CTRL_MSG;
  a_stream_owner: assert property (@(posedge clk) disable iff (!sva_en_q)
      stream_busy |-> sys_busy && !array_busy && !gemv_busy && !dma_dispatch &&
                      !dma_sram_en && !sys_sram_w_en &&
                      (!sys_sram_a_en || (sys_sram_a_we && !dma_busy)))
    else `TACCEL_SVA_CTRL_MSG;
  a_stream_data: assert property (@(posedge clk) disable iff (!sva_en_q)
      stream_beat |-> stream_busy && dma_busy && m_axi_r_valid && m_axi_r_ready)
    else `TACCEL_SVA_CTRL_MSG;

  a_matmul_owner: assert property (@(posedge clk) disable iff (!sva_en_q)
      sys_dispatch |=> (sys_busy && (gemv_busy == $past(insn_gemv)) &&
                         (stream_busy == $past(stream_start)) &&
                         $onehot({array_busy, gemv_busy, stream_busy})))
    else `TACCEL_SVA_CTRL_MSG;

  // With SYS_DMA_OVERLAP=0 (serialized control build) the DMA and the systolic
  // controller cannot run independent instructions together.
  a_no_dma_sys_overlap_when_serialized: assert property (@(posedge clk) disable iff (!sva_en_q)
      !SYS_DMA_OVERLAP && !stream_busy |-> !(dma_busy && sys_busy))
    else `TACCEL_SVA_CTRL_MSG;

  // LOAD/STORE retires exactly when it was dispatched in the previous cycle
  // (the sequential retry arm must mirror the combinational dispatch term, or
  // the instruction retires without running / runs without retiring).
  a_dma_retire_iff_dispatch: assert property (@(posedge clk) disable iff (!sva_en_q)
      retire_dma_w == $past(dma_dispatch))
    else `TACCEL_SVA_CTRL_MSG;

  // MATMUL retires exactly when it was dispatched in the previous cycle.
  a_sys_retire_iff_dispatch: assert property (@(posedge clk) disable iff (!sva_en_q)
      retire_sys_w == $past(sys_dispatch))
    else `TACCEL_SVA_CTRL_MSG;

  // An SFU instruction retires exactly when it was dispatched in the previous cycle.
  a_sfu_retire_iff_dispatch: assert property (@(posedge clk) disable iff (!sva_en_q)
      retire_sfu_w == $past(sfu_dispatch))
    else `TACCEL_SVA_CTRL_MSG;

  // HALT is an implicit full barrier: while any engine is busy it does not
  // retire, it waits in ISSUE (or the run ends in FAULT if that engine faults).
  a_halt_waits_for_engines: assert property (@(posedge clk) disable iff (!sva_en_q)
      ((ctrl_state == CS_ISSUE) && (insn_opcode == 5'(OP_HALT)) && any_busy_w)
      |=> ((ctrl_state == CS_ISSUE) || (ctrl_state == CS_FAULT)))
    else `TACCEL_SVA_CTRL_MSG;

  // done means every side effect of the program is complete: no engine is busy.
  a_done_implies_idle: assert property (@(posedge clk) disable iff (!sva_en_q)
      done |-> !any_busy_w)
    else `TACCEL_SVA_CTRL_MSG;

  // PROGRAM CONTRACT (mirrors obs_forbidden_overlap_violation_q): SET_SCALE
  // must not coincide with the SFU's scale write-back; the regfile write mux
  // silently drops the SET_SCALE.
  a_scale_write_conflict: assert property (@(posedge clk) disable iff (!sva_en_q)
      !(scale_we && sfu_scale_we_w))
    else `TACCEL_SVA_CTRL_MSG;

  // =========================================================================
  // Self-test hook (not a design rule), only in a build with
  // +define+TACCEL_SVA_SELFTEST: with +sva_selftest the assertion below fails
  // on the first checked clock, which proves that assertions are compiled in
  // and switched on in the binary at hand.
  // =========================================================================
`ifdef TACCEL_SVA_SELFTEST
  bit sva_selftest;
  initial sva_selftest = ($test$plusargs("sva_selftest") != 0);

  // Not a design rule: fails on purpose when the bench is run with +sva_selftest.
  a_selftest_canary: assert property (@(posedge clk) disable iff (!sva_en_q)
      !sva_selftest)
    else $error("SVA selftest cyc=%0d: +sva_selftest was given and the assertions are active", cyc_q);
`endif

  // =========================================================================
  // Cover points: did a bench actually reach the interesting antecedents?
  // Counted only in a --coverage / --coverage-user build; free otherwise.
  // =========================================================================
  c_ar_stalled:        cover property (@(posedge clk) disable iff (!sva_en_q) m_axi_ar_valid && !m_axi_ar_ready);
  c_aw_stalled:        cover property (@(posedge clk) disable iff (!sva_en_q) m_axi_aw_valid && !m_axi_aw_ready);
  c_w_stalled:         cover property (@(posedge clk) disable iff (!sva_en_q) m_axi_w_valid && !m_axi_w_ready);
  c_w_multibeat:       cover property (@(posedge clk) disable iff (!sva_en_q) m_axi_w_valid && m_axi_w_ready && !m_axi_w_last);
  c_ar_ends_at_4k:     cover property (@(posedge clk) disable iff (!sva_en_q) m_axi_ar_valid && (({1'b0, m_axi_ar_addr[11:4]} + {1'b0, m_axi_ar_len}) == 9'd255) && (m_axi_ar_len != 8'h00));
  c_aw_ends_at_4k:     cover property (@(posedge clk) disable iff (!sva_en_q) m_axi_aw_valid && (({1'b0, m_axi_aw_addr[11:4]} + {1'b0, m_axi_aw_len}) == 9'd255));
  c_sram_collision:    cover property (@(posedge clk) disable iff (!sva_en_q) sram_collision_w);
  c_sys_oob:           cover property (@(posedge clk) disable iff (!sva_en_q) sys_oob_w);
  c_sram_a_oob:        cover property (@(posedge clk) disable iff (!sva_en_q) sram_a_oob_w);
  c_sram_b_oob:        cover property (@(posedge clk) disable iff (!sva_en_q) sram_b_oob_w);
  c_a_and_s_same_cycle: cover property (@(posedge clk) disable iff (!sva_en_q) sram_a_en && sys_sram_a_en);
  c_dma_sys_overlap:   cover property (@(posedge clk) disable iff (!sva_en_q) dma_busy && sys_busy);
  c_ext_fault_running: cover property (@(posedge clk) disable iff (!sva_en_q) ext_fault_w && ctrl_running_w);
  c_ext_fault_in_issue: cover property (@(posedge clk) disable iff (!sva_en_q) ext_fault_w && (ctrl_state == CS_ISSUE));
  c_fault_clocked:     cover property (@(posedge clk) disable iff (!sva_en_q) fault);
  c_done_clocked:      cover property (@(posedge clk) disable iff (!sva_en_q) done);
  c_halt_waiting:      cover property (@(posedge clk) disable iff (!sva_en_q) (ctrl_state == CS_ISSUE) && (insn_opcode == 5'(OP_HALT)) && any_busy_w);
  c_dma_dispatch:      cover property (@(posedge clk) disable iff (!sva_en_q) dma_dispatch);
  c_sys_dispatch:      cover property (@(posedge clk) disable iff (!sva_en_q) sys_dispatch);
  c_sfu_dispatch:      cover property (@(posedge clk) disable iff (!sva_en_q) sfu_dispatch);
  c_helper_dispatch:   cover property (@(posedge clk) disable iff (!sva_en_q) helper_dispatch);
  c_issue_retry:       cover property (@(posedge clk) disable iff (!sva_en_q) (ctrl_state == CS_ISSUE) && $past(ctrl_state == CS_ISSUE));

endmodule

`undef TACCEL_SVA_AXI_MSG
`undef TACCEL_SVA_SRAM_MSG
`undef TACCEL_SVA_CTRL_MSG

// One checker instance inside taccel_top. Port expressions are resolved in
// taccel_top's scope, including the controller's state and saved key span.
bind taccel_top taccel_sva #(
  .DRAM_SIZE       (DRAM_SIZE),
  .SYS_DMA_OVERLAP (SYS_DMA_OVERLAP)
) u_taccel_sva (
  .clk                    (clk),
  .rst_n                  (rst_n),
  .m_axi_ar_addr          (m_axi_ar_addr),
  .m_axi_ar_valid         (m_axi_ar_valid),
  .m_axi_ar_len           (m_axi_ar_len),
  .m_axi_ar_size          (m_axi_ar_size),
  .m_axi_ar_burst         (m_axi_ar_burst),
  .m_axi_ar_ready         (m_axi_ar_ready),
  .m_axi_r_valid          (m_axi_r_valid),
  .m_axi_r_last           (m_axi_r_last),
  .m_axi_r_ready          (m_axi_r_ready),
  .m_axi_aw_addr          (m_axi_aw_addr),
  .m_axi_aw_len           (m_axi_aw_len),
  .m_axi_aw_size          (m_axi_aw_size),
  .m_axi_aw_burst         (m_axi_aw_burst),
  .m_axi_aw_valid         (m_axi_aw_valid),
  .m_axi_aw_ready         (m_axi_aw_ready),
  .m_axi_w_data           (m_axi_w_data),
  .m_axi_w_strb           (m_axi_w_strb),
  .m_axi_w_valid          (m_axi_w_valid),
  .m_axi_w_last           (m_axi_w_last),
  .m_axi_w_ready          (m_axi_w_ready),
  .m_axi_b_valid          (m_axi_b_valid),
  .m_axi_b_ready          (m_axi_b_ready),
  .ar_is_dma              (select_dma_ar_w),
  .dma_base_addr          (addr_rdata),
  .dma_dram_off           (dma_offset),
  .dma_xfer_len           (dma_length),
  .dma_buf                (insn.m_buf_id),
  .dma_sram_off           (insn.m_sram_off),
  .dma_transpose          (insn.m_transpose),
  .key_begin_q            (u_ctrl.key_begin_q),
  .key_end_q              (u_ctrl.key_end_q),
  .done                   (done),
  .fault                  (fault),
  .fault_code             (fault_code),
  .ctrl_state             (u_ctrl.state),
  .insn_opcode            (insn.opcode),
  .insn_illegal           (insn.illegal),
  .fetch_req              (fetch_req),
  .ext_fault_w            (ext_fault_w),
  .ext_fault_code_w       (ext_fault_code_w),
  .dma_dispatch           (dma_dispatch),
  .sys_dispatch           (sys_dispatch),
  .sfu_dispatch           (sfu_dispatch),
  .helper_dispatch        (helper_dispatch),
  .dma_busy               (dma_busy),
  .sys_busy               (sys_busy),
  .gemv_busy              (gemv_busy),
  .array_busy             (array_busy),
  .insn_gemv              (insn.gemv),
  .stream_start           (stream_start),
  .stream_busy            (stream_busy),
  .stream_beat            (stream_beat),
  .sfu_busy               (sfu_busy),
  .helper_busy            (helper_busy),
  .scale_we               (scale_we),
  .addr_lo_we             (addr_lo_we),
  .addr_hi_we             (addr_hi_we),
  .tile_we                (tile_we),
  .attn_we                (attn_we),
  .sfu_scale_we_w         (sfu_scale_we_w),
  .obs_retire_pulse_w     (obs_retire_pulse_w),
  .obs_retire_opcode_w    (obs_retire_opcode_w),
  .sram_a_en              (sram_a_en),
  .sram_a_we              (sram_a_we),
  .sram_a_buf             (sram_a_buf),
  .sram_a_row             (sram_a_row),
  .sram_a_fault           (sram_a_fault),
  .helper_sram_a_en       (helper_sram_a_en),
  .sfu_sram_a_en          (sfu_sram_a_en),
  .dma_sram_en            (dma_sram_en),
  .sys_sram_a_en          (sys_sram_a_en),
  .sys_sram_a_we          (sys_sram_a_we),
  .sys_sram_a_buf         (sys_sram_a_buf),
  .sys_sram_a_row         (sys_sram_a_row),
  .sram_s_fault           (sram_s_fault),
  .sram_s_collision       (sram_s_collision),
  .sram_b_en              (sram_b_en),
  .sram_b_buf             (sram_b_buf),
  .sram_b_row             (sram_b_row),
  .sram_b_fault           (sram_b_fault),
  .helper_sram_b_en       (helper_sram_b_en),
  .sfu_sram_b_en          (sfu_sram_b_en),
  .sys_sram_b_en          (sys_sram_b_en),
  .sys_sram_w_en          (sys_sram_w_en),
  .sys_sram_w_row         (sys_sram_w_row),
  .sram_w_fault           (sram_w_fault),
  .sys_sram_fault_now     (sys_sram_fault_now),
  .sys_sram_fault_latched (sys_sram_fault_latched)
);

`endif // TACCEL_SVA_SV
