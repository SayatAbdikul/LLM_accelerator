// TACCEL top-level: fetch -> decode -> issue -> execute.
//
// Phase 2 additions:
//   - DMA engine instantiated (LOAD/STORE via AXI4 master)
//   - SRAM Port A connected to DMA engine
//   - AXI write channels (AW/W/B) connected to DMA engine
//   - New ports: m_axi_aw_len, m_axi_aw_size, m_axi_aw_burst
//
// Phase 3 additions:
//   - Systolic controller instantiated
//   - sys_busy now driven by systolic controller (not stubbed)
//   - SRAM port arbitration between DMA and systolic controller
//
// Phase B DMA productionization:
//   - explicit AR grant tracking for fetch vs DMA
//   - burst-boundary fetch interleave between DMA read bursts
//   - R channel ownership based on the accepted AR request
//
// Phase C helper engine:
//   - blocking SRAM-local helper path for BUF_COPY / VADD / REQUANT
//   - helper owns SRAM ahead of DMA / systolic while active
//
// Stage D SFU engine:
//   - asynchronous SOFTMAX / LAYERNORM / GELU path
//   - serialized against helper / DMA / systolic at dispatch time
//   - SFU owns SRAM ahead of DMA / systolic while active
//
// This module is mostly glue:
//   - arbitrate shared AXI read access between fetch and DMA
//   - arbitrate shared SRAM ports between helper, DMA, and systolic
//   - fan out decoded instruction fields to the right execution unit
//   - collapse submodule faults into one architectural fault path

`ifndef TACCEL_TOP_SV
`define TACCEL_TOP_SV

`include "taccel_pkg.sv"
`include "gemv_controller.svh"
`include "stream_gemv.svh"

module taccel_top
  import taccel_pkg::*;
#(
  parameter int SYSTOLIC_ARCH_MODE = SYS_MODE_DEFAULT,
  parameter int DRAM_SIZE = 1 << 24,
  // Phase-2 SFU migration toggle, propagated to sfu_engine. 0 = behavioral
  // real+DPI (default, cosim-pinned); 1 = synthesizable RTL path for
  // migrated ops (gen-2 compute + latches + 0x1F).
  parameter int SFU_SYNTH_MODE = 0,
  // Phase-2 blocking_helper toggle. 0 = DPI (default), 1 = synthesizable
  // dequant_add_pack via 16-lane parallel Phase-1 primitive chain.
  parameter int HELPER_SYNTH_MODE = 0,
  // Opt-in until the corrected unbuffered baseline and buffered candidate
  // have been measured with identical datapath/memory settings.
  parameter bit FETCH_BUFFER_ENABLE = 1'b0,
  // Allow DMA || Systolic concurrency (the weight-prefetch lever). Separate
  // A/S channels permit accesses to different physical buffers; simultaneous
  // same-buffer requests fault. Set 0 for the serialized measurement control.
  parameter bit SYS_DMA_OVERLAP = 1'b1,
  // Removing the optional single-query datapath makes its escape fault.
  parameter bit GEMV_ENABLE = 1'b1,
  parameter bit STREAM_GEMV_ENABLE = 1'b0
)
(
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  output logic        done,
  output logic        fault,
  output logic [3:0]  fault_code,

  // --- AXI4 master (128-bit) ---
  // Read address channel
  output logic [AXI_ADDR_W-1:0] m_axi_ar_addr,
  output logic                   m_axi_ar_valid,
  output logic [7:0]             m_axi_ar_len,
  output logic [2:0]             m_axi_ar_size,
  output logic [1:0]             m_axi_ar_burst,
  input  logic                   m_axi_ar_ready,

  // Read data channel
  input  logic [AXI_DATA_W-1:0] m_axi_r_data,
  input  logic [1:0]             m_axi_r_resp,
  input  logic                   m_axi_r_valid,
  input  logic                   m_axi_r_last,
  output logic                   m_axi_r_ready,

  // Write address channel
  output logic [AXI_ADDR_W-1:0] m_axi_aw_addr,
  output logic [7:0]             m_axi_aw_len,
  output logic [2:0]             m_axi_aw_size,
  output logic [1:0]             m_axi_aw_burst,
  output logic                   m_axi_aw_valid,
  input  logic                   m_axi_aw_ready,

  // Write data channel
  output logic [AXI_DATA_W-1:0] m_axi_w_data,
  output logic [15:0]            m_axi_w_strb,
  output logic                   m_axi_w_valid,
  output logic                   m_axi_w_last,
  input  logic                   m_axi_w_ready,

  // Write response channel
  input  logic [1:0]             m_axi_b_resp,
  input  logic                   m_axi_b_valid,
  output logic                   m_axi_b_ready
);

  // =========================================================================
  // Internal wires
  // =========================================================================

  // --- Fetch unit AXI connections (before arbitration mux) ---
  logic [AXI_ADDR_W-1:0] fetch_ar_addr;
  logic                   fetch_ar_valid;
  logic                   fetch_ar_ready;
  logic                   fetch_r_valid;
  logic                   fetch_r_ready;
  logic                   fetch_invalidate_w;
  logic                   fetch_store_active_q;

  // Report actual elaborated settings, independent of harness build flags.
  logic [1:0] obs_sfu_synth_mode_w /* verilator public_flat_rd */;
  logic [1:0] obs_helper_synth_mode_w /* verilator public_flat_rd */;
  logic       obs_fetch_buffer_enable_w /* verilator public_flat_rd */;
  logic [63:0] obs_fetch_read_count_q /* verilator public_flat_rd */;
  assign obs_sfu_synth_mode_w = 2'(SFU_SYNTH_MODE);
  assign obs_helper_synth_mode_w = 2'(HELPER_SYNTH_MODE);
  assign obs_fetch_buffer_enable_w = FETCH_BUFFER_ENABLE;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      fetch_store_active_q <= 1'b0;
      obs_fetch_read_count_q <= 64'h0;
    end else begin
      // Invalidate from dispatch through completion of every STORE, including
      // all its bursts. The ISA permits writes to instruction memory; no cache
      // hit or delayed refill may survive such a write. Loads do not invalidate.
      if (dma_dispatch)
        fetch_store_active_q <= dma_is_store;
      else if (!dma_busy)
        fetch_store_active_q <= 1'b0;
      if (start && !obs_run_active_q && !done && !fault)
        obs_fetch_read_count_q <= 64'h0;
      else if (fetch_ar_valid && fetch_ar_ready)
        obs_fetch_read_count_q <= obs_fetch_read_count_q + 64'd1;
    end
  end
  assign fetch_invalidate_w = start | fetch_store_active_q |
                              (dma_dispatch && dma_is_store);

  // --- DMA engine AXI connections ---
  logic [AXI_ADDR_W-1:0] dma_ar_addr;
  logic [7:0]             dma_ar_len;
  logic                   dma_ar_valid;
  logic                   dma_ar_ready;
  logic                   dma_r_valid;
  logic                   dma_r_ready;
  logic                   dma_r_owner_q;
  logic                   rd_inflight_q;
  logic                   prefer_fetch_after_dma_q;
  logic                   select_dma_ar_w;
  logic                   select_fetch_ar_w;
  logic                   ar_grant_held_q;
  logic                   ar_grant_dma_q;

  // AR arbitration: only one read request may be in flight at a time. DMA gets
  // default priority, but after each completed DMA burst we allow one pending
  // fetch read to slip in before the next DMA burst is launched.
  logic dma_rd_busy;

  always_comb begin
    select_dma_ar_w   = 1'b0;
    select_fetch_ar_w = 1'b0;

    if (!rd_inflight_q) begin
      // AXI VALID and its payload must remain stable until READY. A newly
      // pending fetch cannot steal a DMA grant already offered to the slave
      // (or vice versa), even if the burst-boundary preference favors it.
      if (ar_grant_held_q) begin
        select_dma_ar_w = ar_grant_dma_q;
        select_fetch_ar_w = !ar_grant_dma_q;
      end else if (dma_ar_valid && fetch_ar_valid) begin
        if (prefer_fetch_after_dma_q)
          select_fetch_ar_w = 1'b1;
        else
          select_dma_ar_w = 1'b1;
      end else if (dma_ar_valid) begin
        select_dma_ar_w = 1'b1;
      end else if (fetch_ar_valid) begin
        select_fetch_ar_w = 1'b1;
      end
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      dma_r_owner_q            <= 1'b0;
      rd_inflight_q            <= 1'b0;
      prefer_fetch_after_dma_q <= 1'b0;
      ar_grant_held_q          <= 1'b0;
      ar_grant_dma_q           <= 1'b0;
    end else begin
      if (m_axi_ar_valid && !m_axi_ar_ready) begin
        ar_grant_held_q <= 1'b1;
        ar_grant_dma_q <= select_dma_ar_w;
      end
      if (m_axi_ar_valid && m_axi_ar_ready) begin
        ar_grant_held_q <= 1'b0;
        dma_r_owner_q <= select_dma_ar_w;
        rd_inflight_q <= 1'b1;
        if (select_fetch_ar_w)
          prefer_fetch_after_dma_q <= 1'b0;
      end

      if (rd_inflight_q && m_axi_r_valid && m_axi_r_ready && m_axi_r_last) begin
        rd_inflight_q <= 1'b0;
        if (dma_r_owner_q)
          prefer_fetch_after_dma_q <= 1'b1;
      end
    end
  end

  assign m_axi_ar_addr  = select_dma_ar_w ? dma_ar_addr : fetch_ar_addr;
  assign m_axi_ar_len   = select_dma_ar_w ? dma_ar_len  : 8'h00;
  assign m_axi_ar_size  = 3'b100;   // 16 bytes/beat
  assign m_axi_ar_burst = 2'b01;    // INCR
  assign m_axi_ar_valid = select_dma_ar_w | select_fetch_ar_w;

  assign dma_ar_ready   = m_axi_ar_ready & select_dma_ar_w;
  assign fetch_ar_ready = m_axi_ar_ready & select_fetch_ar_w;

  // R channel routing follows the owner captured when the winning AR request is
  // accepted, which keeps fetch and DMA from inferring ownership heuristically.
  assign dma_r_valid    = m_axi_r_valid &  rd_inflight_q &  dma_r_owner_q;
  assign fetch_r_valid  = m_axi_r_valid &  rd_inflight_q & ~dma_r_owner_q;
  assign m_axi_r_ready  = rd_inflight_q ? (dma_r_owner_q ? dma_r_ready : fetch_r_ready)
                                        : 1'b0;

  // AXI write: fixed protocol fields (DMA always uses 16B/INCR)
  assign m_axi_aw_size  = 3'b100;
  assign m_axi_aw_burst = 2'b01;

  // --- Instruction pipeline ---
  logic [55:0]    pc;
  logic           fetch_req;
  logic           insn_valid_w;
  logic [63:0]    insn_data_w;
  logic [63:0]    insn_data_q;
  decoded_insn_t  insn;
  logic           fetch_fault_w;
  logic [3:0]     fetch_fault_code_w;

  // Register file control signals
  logic        scale_we;
  logic [3:0]  scale_waddr;
  logic [15:0] scale_wdata;
  logic        addr_lo_we, addr_hi_we;
  logic [1:0]  addr_wsel;
  logic [27:0] addr_imm28;
  logic        tile_we;
  logic [9:0]  tile_m_in, tile_n_in, tile_k_in;
  logic [11:0] m_exact_in;
  logic [9:0]  tile_m, tile_n, tile_k;
  logic [11:0] m_exact;   // SFU rows (0 = full tiles). GEMV also requires 1.
  logic        tile_valid;
  logic        attn_we;
  logic [11:0] attn_query_row_base_in;
  logic [11:0] attn_valid_kv_len_in;
  logic [1:0]  attn_mode_in;
  logic        attn_valid /* verilator public_flat_rd */;
  logic [11:0] attn_query_row_base /* verilator public_flat_rd */;
  logic [11:0] attn_valid_kv_len /* verilator public_flat_rd */;
  logic [1:0]  attn_mode /* verilator public_flat_rd */;
  logic [15:0] scale_rdata0, scale_rdata1, scale_rdata2, scale_rdata3;
  logic [55:0] addr_rdata;
  logic [1:0]  helper_src1_buf_w, helper_src2_buf_w, helper_dst_buf_w;
  logic [15:0] helper_src1_off_w, helper_src2_off_w, helper_dst_off_w;

  // Dispatch signals
  logic dma_dispatch, sys_dispatch, sfu_dispatch, helper_dispatch;

  // Explicit intermediate: Icarus fails to evaluate complex expressions in port
  // connections (e.g. enum comparisons), so we pull is_store out to a named wire.
  logic dma_is_store;
  assign dma_is_store = (insn_data_q[63:59] == 5'(OP_STORE));
  // BUF_COPY uses the B-type field aliases instead of the R-type aliases used
  // by VADD / REQUANT, so remap the helper inputs here once.
  assign helper_src1_buf_w = (insn.opcode == OP_BUF_COPY) ? insn.b_src_buf : insn.src1_buf;
  assign helper_src1_off_w = (insn.opcode == OP_BUF_COPY) ? insn.b_src_off : insn.src1_off;
  assign helper_src2_buf_w = (insn.opcode == OP_BUF_COPY) ? 2'b00 : insn.src2_buf;
  assign helper_src2_off_w = (insn.opcode == OP_BUF_COPY) ? 16'h0 : insn.src2_off;
  assign helper_dst_buf_w  = (insn.opcode == OP_BUF_COPY) ? insn.b_dst_buf : insn.dst_buf;
  assign helper_dst_off_w  = (insn.opcode == OP_BUF_COPY) ? insn.b_dst_off : insn.dst_off;

  // DMA engine status
  logic       dma_busy /* verilator public_flat_rd */;
  logic       dma_fault_w;
  logic [3:0] dma_fault_code_w;
  logic       dma_sram_fault_w;

  logic       ext_fault_w;
  logic [3:0] ext_fault_code_w;
  logic       helper_fault_w;
  logic [3:0] helper_fault_code_w;
  logic       sfu_fault_w;
  logic [3:0] sfu_fault_code_w;
  logic       sys_sram_fault_now;
  logic       sys_sram_fault_latched;

  // #114: public_flat_rd exposes the systolic-idle level so run_program's
  // ACCUM snapshot capture can wait for ST_DRAIN_WR to settle ACCUM before
  // reading (the snapshot anchor PC can retire mid-drain). Pure Verilator
  // pragma — no RTL/synthesis semantic change (taccel_top house style).
  logic sys_busy /* verilator public_flat_rd */;
  logic gemv_busy /* verilator public_flat_rd */;
  logic array_busy;
  logic stream_busy /* verilator public_flat_rd */;
  logic stream_start, dma_transfer_en;
  logic stream_beat;
  // The runner samples after the rising edge, when combinational RVALID
  // can already describe the next burst. Capture the accepted event here.
  logic obs_stream_beat_q /* verilator public_flat_rd */;
  always_ff @(posedge clk or negedge rst_n)
    if (!rst_n) obs_stream_beat_q <= 0;
    else obs_stream_beat_q <= stream_beat;
  logic [15:0] stream_beats, dma_length, dma_offset;
  assign stream_start = STREAM_GEMV_ENABLE && sys_dispatch && insn.stream_gemv;
  assign dma_length = stream_start ? stream_beats : insn.m_xfer_len;
  assign dma_offset = stream_start ? 16'd0 : insn.m_dram_off;
  logic sfu_busy /* verilator public_flat_rd */, helper_busy /* verilator public_flat_rd */;

  // -----------------------------------------------------------------------
  // Internal-only observability state used by the Verilator program runner.
  // These signals intentionally stay off the architectural interface.
  // -----------------------------------------------------------------------
  logic         obs_retire_pulse_w /* verilator public_flat_rd */;
  logic [55:0]  obs_retire_pc_w /* verilator public_flat_rd */;
  logic [4:0]   obs_retire_opcode_w /* verilator public_flat_rd */;
  logic         obs_ctrl_fault_pulse_w /* verilator public_flat_rd */;
  logic [3:0]   obs_ctrl_fault_code_w /* verilator public_flat_rd */;
  logic [55:0]  obs_ctrl_fault_pc_w /* verilator public_flat_rd */;
  logic [4:0]   obs_ctrl_fault_opcode_w /* verilator public_flat_rd */;
  logic         obs_sync_wait_dma_w /* verilator public_flat_rd */;
  logic         obs_sync_wait_sys_w /* verilator public_flat_rd */;
  logic         obs_sync_wait_sfu_w /* verilator public_flat_rd */;

  logic         obs_run_active_q /* verilator public_flat_rd */;
  logic [63:0]  obs_cycle_count_q /* verilator public_flat_rd */;
  logic [63:0]  obs_retired_insn_count_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sync_wait_dma_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sync_wait_sys_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sync_wait_sfu_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_dma_burst_count_q /* verilator public_flat_rd */;
  logic [63:0]  obs_dma_beat_count_q /* verilator public_flat_rd */;
  logic [63:0]  obs_helper_busy_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sfu_busy_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_busy_cycles_q /* verilator public_flat_rd */;
  logic [2:0]   sys_obs_phase_w;
  logic         sys_obs_step_enable_w;
  logic [63:0]  obs_sys_load_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_data_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_k_boundary_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_flush_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_drain_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_other_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_compute_steps_q /* verilator public_flat_rd */;
  logic [63:0]  obs_dma_read_burst_count_q /* verilator public_flat_rd */;
  logic [63:0]  obs_dma_write_burst_count_q /* verilator public_flat_rd */;
  logic [63:0]  obs_dma_read_beat_count_q /* verilator public_flat_rd */;
  logic [63:0]  obs_dma_write_beat_count_q /* verilator public_flat_rd */;
  logic         obs_fault_valid_q /* verilator public_flat_rd */;
  logic [55:0]  obs_fault_pc_q /* verilator public_flat_rd */;
  logic [4:0]   obs_fault_opcode_q /* verilator public_flat_rd */;
  logic         obs_fault_opcode_valid_q /* verilator public_flat_rd */;
  logic [2:0]   obs_fault_source_q /* verilator public_flat_rd */;
  logic [3:0]   obs_fault_code_q /* verilator public_flat_rd */;
  logic         obs_forbidden_overlap_violation_q /* verilator public_flat_rd */;
  logic [55:0]  obs_dma_issue_pc_q /* verilator public_flat_rd */;
  logic [4:0]   obs_dma_issue_opcode_q /* verilator public_flat_rd */;
  logic [55:0]  obs_sys_issue_pc_q /* verilator public_flat_rd */;
  logic [4:0]   obs_sys_issue_opcode_q /* verilator public_flat_rd */;
  logic [55:0]  obs_helper_issue_pc_q /* verilator public_flat_rd */;
  logic [4:0]   obs_helper_issue_opcode_q /* verilator public_flat_rd */;
  logic [55:0]  obs_sfu_issue_pc_q /* verilator public_flat_rd */;
  logic [4:0]   obs_sfu_issue_opcode_q /* verilator public_flat_rd */;

  // Shared-Port-A arbitration losses (DMA vs systolic).
  //
  // The Port-A mux below is FIXED PRIORITY with NO backpressure
  // (helper > sfu > dma > systolic), and neither the DMA engine nor the
  // systolic controller has a grant/stall input. A losing request is therefore
  // SILENTLY DROPPED: its write never lands, or its read returns the winner's
  // row. `obs_forbidden_overlap_violation_q` does not cover this pair, because
  // DMA || Systolic is the one LEGAL concurrency (control_unit.sv:587,590 — the
  // weight-prefetch lever). But that lever only moved the systolic's WEIGHT READ
  // to the dedicated Port W; the systolic still drives shared Port A in six
  // states (src2 stream reads when src2 is not WBUF, the drain RMW read, the
  // drain write, and the preclear write). So DMA || Systolic is byte-exact
  // EMPIRICALLY, not BY CONSTRUCTION, and nothing measures it.
  //
  //   cobusy  — the DENOMINATOR. A zero loss count proves nothing if the two
  //             engines never actually overlap in the run being measured.
  //   lost    — cycles where the systolic asserted Port A and the mux picked
  //             someone else. ANY of these is real corruption: a dropped ACCUM
  //             write, or a src2 read that latches the winner's row.
  //   lost_wr — of those, the WRITES (silent data loss into ACCUM).
  //   lost_{abuf,wbuf,accum} — bucketed by the systolic's TARGET buffer, which
  //             forks the fix. An ACCUM/WBUF loss is cured by splitting the
  //             shared bus per buffer — the SRAMs beneath are already three
  //             separate dual-port macros (sram_subsystem.sv). An ABUF loss is
  //             SAME-buffer contention against the DMA's KV re-read, and needs
  //             real dual-port arbitration instead.
  logic [63:0]  obs_dma_sys_cobusy_cycles_q /* verilator public_flat_rd */;
  // T0.2 fetch/DMA read-port contention. The fetch unit and the DMA share ONE
  // single-outstanding AXI read port (see the AR arbiter above); a fetch that
  // wants the port while it is busy stalls dispatch. This counts those cycles so
  // the overlap campaign (T1) does not misattribute fetch stalls to "exposed
  // DMA" — it is the instrument that decides whether the T2 instruction
  // prefetch buffer must land before or after the aggressive DMA overlap.
  logic [63:0]  obs_fetch_ar_stall_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_porta_lost_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_porta_lost_wr_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_porta_lost_abuf_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_porta_lost_wbuf_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_porta_lost_accum_q /* verilator public_flat_rd */;
  // The ACCUM losses split into two VERY different things, and the whole
  // correctness question turns on the ratio:
  //   preclear — ST_DST_CLEAR_WR, which writes zeros that ST_DRAIN_WR later
  //              overwrites unconditionally. Dropping one is HARMLESS.
  //   drain    — ST_DRAIN_WR, a real accumulator result. Dropping one CORRUPTS
  //              the matmul output, silently and permanently.
  logic [63:0]  obs_sys_porta_lost_preclear_q /* verilator public_flat_rd */;
  logic [63:0]  obs_sys_porta_lost_drain_q /* verilator public_flat_rd */;
  logic         obs_sys_porta_lost_w;
  logic         sys_a_preclear_w;

  // Phase buckets partition systolic busy time. Enabled steps are a separate
  // overlapping count (data + flush), not a count of useful/padded MACs.
  // DMA counts sample accepted AXI transfers, including error responses;
  // bytes = 16 * beats under this core's fixed full-beat transfer contract.
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      obs_sys_load_cycles_q <= 0;
      obs_sys_data_cycles_q <= 0;
      obs_sys_k_boundary_cycles_q <= 0;
      obs_sys_flush_cycles_q <= 0;
      obs_sys_drain_cycles_q <= 0;
      obs_sys_other_cycles_q <= 0;
      obs_sys_compute_steps_q <= 0;
      obs_dma_read_burst_count_q <= 0;
      obs_dma_write_burst_count_q <= 0;
      obs_dma_read_beat_count_q <= 0;
      obs_dma_write_beat_count_q <= 0;
    end else if (start && !obs_run_active_q && !done && !fault) begin
      obs_sys_load_cycles_q <= 0;
      obs_sys_data_cycles_q <= 0;
      obs_sys_k_boundary_cycles_q <= 0;
      obs_sys_flush_cycles_q <= 0;
      obs_sys_drain_cycles_q <= 0;
      obs_sys_other_cycles_q <= 0;
      obs_sys_compute_steps_q <= 0;
      obs_dma_read_burst_count_q <= 0;
      obs_dma_write_burst_count_q <= 0;
      obs_dma_read_beat_count_q <= 0;
      obs_dma_write_beat_count_q <= 0;
    end else begin
      if (obs_run_active_q) begin
        case (sys_obs_phase_w)
          3'd1: obs_sys_load_cycles_q <= obs_sys_load_cycles_q + 64'd1;
          3'd2: obs_sys_data_cycles_q <= obs_sys_data_cycles_q + 64'd1;
          3'd3: obs_sys_k_boundary_cycles_q <= obs_sys_k_boundary_cycles_q + 64'd1;
          3'd4: obs_sys_flush_cycles_q <= obs_sys_flush_cycles_q + 64'd1;
          3'd5: obs_sys_drain_cycles_q <= obs_sys_drain_cycles_q + 64'd1;
          3'd6: obs_sys_other_cycles_q <= obs_sys_other_cycles_q + 64'd1;
          default: ;
        endcase
        if (sys_obs_step_enable_w)
          obs_sys_compute_steps_q <= obs_sys_compute_steps_q + 64'd1;
      end
      // Match the existing aggregate DMA counters' acceptance window even
      // when a transfer was still in flight at an architectural fault.
      if (dma_ar_valid && dma_ar_ready)
        obs_dma_read_burst_count_q <= obs_dma_read_burst_count_q + 64'd1;
      if (m_axi_aw_valid && m_axi_aw_ready)
        obs_dma_write_burst_count_q <= obs_dma_write_burst_count_q + 64'd1;
      if (dma_r_valid && dma_r_ready)
        obs_dma_read_beat_count_q <= obs_dma_read_beat_count_q + 64'd1;
      if (m_axi_w_valid && m_axi_w_ready)
        obs_dma_write_beat_count_q <= obs_dma_write_beat_count_q + 64'd1;
    end
  end

  // THE BUS-SPLIT AUDIT. Decompose DMA-vs-systolic Port-A CO-ACCESS (both engines
  // want the bus in the same cycle) by whether they want the SAME SRAM. This is
  // deliberately independent of who *won*: it measures the hazard, not the
  // outcome, so it stays meaningful after the arbitration changes.
  //
  //   diff_buf — e.g. DMA→WBUF (weight prefetch) vs systolic→ACCUM (drain).
  //              DIFFERENT macros, already dual-ported. A per-buffer fan-out of
  //              Port A resolves these completely: both proceed, same cycle.
  //   same_buf — e.g. DMA→ABUF (the KV re-read) vs systolic←ABUF (attention's
  //              src2 stream, ST_READ_USE). ONE macro, ONE port. A fan-out does
  //              NOT separate these — they need real arbitration, a schedule
  //              guarantee, or a loud fault.
  //
  // same_buf is therefore the number that decides the design. It reads 0 in the
  // decode shape; the open question is prefill / chunked-prefill.
  logic [63:0]  obs_dma_sys_coaccess_same_buf_q /* verilator public_flat_rd */;
  logic [63:0]  obs_dma_sys_coaccess_diff_buf_q /* verilator public_flat_rd */;
  logic         obs_dma_sys_coaccess_w;

  // IS THE INSTRUMENT ALIVE? A `same_buf == 0` result is only meaningful if the
  // two engines *can* target the same buffer at all. These are the marginals:
  // how many cycles each engine spends on Port A pointed at ABUF, independent of
  // the other. If BOTH are non-zero while same_buf is 0, the engines are genuinely
  // TIME-DISJOINT on ABUF (a real finding). If sys_a_abuf is 0, the systolic never
  // touches ABUF on Port A and the whole same-buffer worry was misconceived.
  // Either way we learn which — rather than reading a 0 that could just mean the
  // counter can't see. (This is the co-busy-denominator lesson from Phase 0.)
  logic [63:0]  obs_sys_a_abuf_cycles_q /* verilator public_flat_rd */;
  logic [63:0]  obs_dma_a_abuf_cycles_q /* verilator public_flat_rd */;

  logic         obs_dma_burst_fire_w;
  logic         obs_dma_beat_fire_w;
  logic         obs_terminal_event_w;

  // SRAM Port A requests from helper / SFU / DMA / Systolic
  logic         helper_sram_a_en /* verilator public_flat_rd */, helper_sram_a_we /* verilator public_flat_rd */;
  logic [1:0]   helper_sram_a_buf;
  logic [15:0]  helper_sram_a_row;
  logic [127:0] helper_sram_a_wdata, helper_sram_a_rdata;

  // SRAM Port B requests from helper / SFU / Systolic
  logic         helper_sram_b_en;
  logic [1:0]   helper_sram_b_buf;
  logic [15:0]  helper_sram_b_row;
  logic [127:0] helper_sram_b_rdata;

  logic         sfu_sram_a_en /* verilator public_flat_rd */, sfu_sram_a_we /* verilator public_flat_rd */;
  logic [1:0]   sfu_sram_a_buf;
  logic [15:0]  sfu_sram_a_row;
  logic [127:0] sfu_sram_a_wdata;

  logic         sfu_scale_we_w;
  logic [3:0]   sfu_scale_waddr_w;
  logic [15:0]  sfu_scale_wdata_w;

  logic         sfu_sram_b_en;
  logic [1:0]   sfu_sram_b_buf;
  logic [15:0]  sfu_sram_b_row;
  logic [127:0] sfu_sram_b_rdata;

  logic         dma_sram_en /* verilator public_flat_rd */, dma_sram_we /* verilator public_flat_rd */;
  logic [1:0]   dma_sram_buf;
  logic [15:0]  dma_sram_row;
  logic [127:0] dma_sram_wdata, dma_sram_rdata;

  // The systolic's Port-A-class request. It drives the subsystem's Port S, NOT
  // the shared Port-A mux — that is the bus split.
  logic         sys_sram_a_en /* verilator public_flat_rd */, sys_sram_a_we /* verilator public_flat_rd */;
  logic [1:0]   sys_sram_a_buf   /* verilator public_flat_rd */;
  logic [15:0]  sys_sram_a_row   /* verilator public_flat_rd */;
  logic [127:0] sys_sram_a_wdata /* verilator public_flat_rd */;
  logic [127:0] sys_sram_a_rdata;

  // SRAM Port B request from Systolic
  logic         sys_sram_b_en    /* verilator public_flat_rd */;
  logic [1:0]   sys_sram_b_buf;
  logic [15:0]  sys_sram_b_row   /* verilator public_flat_rd */;
  logic [127:0] sys_sram_b_rdata;

  // SRAM Port W request from Systolic (WBUF-dedicated weight read). Wired
  // directly to the subsystem's W port — no arbitration: the W port reads
  // WBUF.PortB, which is otherwise unused, so the systolic array owns it.
  logic         sys_sram_w_en    /* verilator public_flat_rd */;
  logic [15:0]  sys_sram_w_row   /* verilator public_flat_rd */;
  logic [127:0] sys_sram_w_rdata;

  // Arbitrated SRAM wires. The write-side signals of BOTH channels are read by
  // the testbench write-log artifacts (systolic_debug_artifacts.h), which sweep
  // shared-A and Port-S separately now that the two can write in the same cycle;
  // mark them public so Verilator does not fold them away. Synthesis ignores the
  // attribute.
  logic         sram_a_en, sram_a_we;
  logic [1:0]   sram_a_buf   /* verilator public_flat_rd */;
  logic [15:0]  sram_a_row   /* verilator public_flat_rd */;
  logic [127:0] sram_a_wdata /* verilator public_flat_rd */;
  logic [127:0] sram_a_rdata;
  logic         sram_a_fault;
  // Port S (systolic-dedicated Port-A-class channel). `sram_s_collision` is the
  // same-buffer case a per-buffer fan-out cannot resolve; it becomes a FAULT.
  logic         sram_s_fault;
  logic         sram_s_collision;
  logic         sram_b_en;
  logic [1:0]   sram_b_buf;
  logic [15:0]  sram_b_row;
  logic [127:0] sram_b_rdata;
  logic         sram_b_fault;
  logic         sram_w_fault;

  // Helper gets first access, then SFU, then DMA. Stage D keeps enough
  // serialization at control level that fixed priority is sufficient.
  //
  // THE SYSTOLIC IS NO LONGER IN THIS MUX. It used to sit at the bottom of it,
  // with no backpressure and no grant line, so whenever the DMA wanted Port A in
  // the same cycle the systolic's access was silently discarded while its FSM
  // marched on — 257,406 ACCUM drain writes lost per 124M decode step, every
  // matmul corrupted, no fault, no counter. The two engines were not contending
  // for memory (ABUF/WBUF/ACCUM are three separate dual-port macros); they were
  // contending for a WIRE. The systolic now drives the subsystem's Port S, and
  // the per-buffer fan-out in sram_subsystem.sv lets both proceed in the same
  // cycle whenever they address different macros — which, measured, is always.
  // See docs/phase0_measurement.md.
  assign sram_a_en    = helper_sram_a_en ? helper_sram_a_en
                      : sfu_sram_a_en    ? sfu_sram_a_en
                                         : dma_sram_en;
  assign sram_a_we    = helper_sram_a_en ? helper_sram_a_we
                      : sfu_sram_a_en    ? sfu_sram_a_we
                                         : dma_sram_we;
  assign sram_a_buf   = helper_sram_a_en ? helper_sram_a_buf
                      : sfu_sram_a_en    ? sfu_sram_a_buf
                                         : dma_sram_buf;
  assign sram_a_row   = helper_sram_a_en ? helper_sram_a_row
                      : sfu_sram_a_en    ? sfu_sram_a_row
                                         : dma_sram_row;
  assign sram_a_wdata = helper_sram_a_en ? helper_sram_a_wdata
                      : sfu_sram_a_en    ? sfu_sram_a_wdata
                                         : dma_sram_wdata;

  // Retained as pure observability so the audit keeps reporting a number, and so
  // a regression that reintroduces the drop is visible rather than silent. With
  // the split this can only fire on SAME-buffer contention — which now raises
  // `sram_s_collision` and FAULTS instead of being discarded. It should read 0.
  assign obs_sys_porta_lost_w = sys_sram_a_en & sram_s_collision;

  // Co-access, not loss: both engines want Port A this cycle, regardless of who
  // the fixed-priority mux hands it to. See the declaration comment.
  assign obs_dma_sys_coaccess_w = sys_sram_a_en & dma_sram_en;

  // Only a direct WBUF LOAD issued *after* vector launch can overlap it.
  // The decoder may already point at the next instruction on a data beat.
  logic obs_key_prefetch_q;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n)
      obs_key_prefetch_q <= 1'b0;
    else if (dma_dispatch)
      obs_key_prefetch_q <= SYS_DMA_OVERLAP && gemv_busy &&
          (insn.opcode == OP_LOAD) && (insn.m_buf_id == BUF_WBUF) && !insn.m_transpose;
  end

  assign sram_b_en    = helper_sram_b_en ? helper_sram_b_en
                      : sfu_sram_b_en    ? sfu_sram_b_en
                                         : sys_sram_b_en;
  assign sram_b_buf   = helper_sram_b_en ? helper_sram_b_buf
                      : sfu_sram_b_en    ? sfu_sram_b_buf
                                         : sys_sram_b_buf;
  assign sram_b_row   = helper_sram_b_en ? helper_sram_b_row
                      : sfu_sram_b_en    ? sfu_sram_b_row
                                         : sys_sram_b_row;

  assign helper_sram_a_rdata = sram_a_rdata;
  assign dma_sram_rdata      = sram_a_rdata;
  // sys_sram_a_rdata is driven by the subsystem's Port-S read return (u_sram
  // .s_rdata) — NOT by the shared Port A any more.
  assign helper_sram_b_rdata = sram_b_rdata;
  assign sfu_sram_b_rdata    = sram_b_rdata;
  assign sys_sram_b_rdata    = sram_b_rdata;
  assign dma_sram_fault_w = dma_sram_en & sram_a_fault;
  // The systolic's Port-A fault used to be masked behind `~dma_sram_en` — i.e.
  // an out-of-bounds systolic address was INVISIBLE precisely when the DMA was
  // also active. That mask was itself a symptom of the shared bus. On Port S the
  // fault is unconditional, and same-buffer contention (which a per-buffer
  // fan-out cannot resolve, and which would otherwise silently drop the access,
  // exactly the bug being fixed) now faults too. A collision is ALWAYS corruption
  // today, so turning it into a halt cannot break a path that currently works.
  assign sys_sram_fault_now = (sys_sram_b_en & ~helper_sram_b_en & sram_b_fault) |
                              sram_s_fault |
                              sram_s_collision |
                              (sys_sram_w_en & sram_w_fault);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n)
      sys_sram_fault_latched <= 1'b0;
    else if (sys_sram_fault_now)
      sys_sram_fault_latched <= 1'b1;
  end

  // Merge all asynchronous or submodule-originated failures into the single
  // external fault input consumed by the control FSM.
  assign ext_fault_w = fetch_fault_w | dma_fault_w | helper_fault_w |
                       sfu_fault_w |
                       sys_sram_fault_now | sys_sram_fault_latched;

  always_comb begin
    if (fetch_fault_w)
      ext_fault_code_w = fetch_fault_code_w;
    else if (dma_fault_w)
      ext_fault_code_w = dma_fault_code_w;
    else if (helper_fault_w)
      ext_fault_code_w = helper_fault_code_w;
    else if (sfu_fault_w)
      ext_fault_code_w = sfu_fault_code_w;
    else if (sys_sram_fault_now || sys_sram_fault_latched)
      ext_fault_code_w = 4'(FAULT_SRAM_OOB);
    else
      ext_fault_code_w = 4'(FAULT_NONE);
  end

  assign obs_dma_burst_fire_w = (dma_ar_valid && dma_ar_ready) ||
                                (m_axi_aw_valid && m_axi_aw_ready);
  assign obs_dma_beat_fire_w  = (dma_r_valid && dma_r_ready) ||
                                (m_axi_w_valid && m_axi_w_ready);
  assign obs_terminal_event_w = obs_ctrl_fault_pulse_w |
                                fetch_fault_w |
                                dma_fault_w |
                                helper_fault_w |
                                sfu_fault_w |
                                sys_sram_fault_now |
                                sys_sram_fault_latched |
                                (obs_retire_pulse_w &&
                                 (obs_retire_opcode_w == 5'(OP_HALT)));

  // Keep run-level counters and latched fault context local to the RTL. The
  // native program runner reads these signals hierarchically after each run
  // without introducing any new architectural debug interface.
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      obs_run_active_q                 <= 1'b0;
      obs_cycle_count_q                <= 64'h0;
      obs_retired_insn_count_q         <= 64'h0;
      obs_sync_wait_dma_cycles_q       <= 64'h0;
      obs_sync_wait_sys_cycles_q       <= 64'h0;
      obs_sync_wait_sfu_cycles_q       <= 64'h0;
      obs_dma_burst_count_q            <= 64'h0;
      obs_dma_beat_count_q             <= 64'h0;
      obs_helper_busy_cycles_q         <= 64'h0;
      obs_sfu_busy_cycles_q            <= 64'h0;
      obs_sys_busy_cycles_q            <= 64'h0;
      obs_fault_valid_q                <= 1'b0;
      obs_fault_pc_q                   <= 56'h0;
      obs_fault_opcode_q               <= 5'h0;
      obs_fault_opcode_valid_q         <= 1'b0;
      obs_fault_source_q               <= 3'(OBS_FAULT_SRC_NONE);
      obs_fault_code_q                 <= 4'(FAULT_NONE);
      obs_forbidden_overlap_violation_q <= 1'b0;
      obs_dma_issue_pc_q               <= 56'h0;
      obs_dma_issue_opcode_q           <= 5'h0;
      obs_sys_issue_pc_q               <= 56'h0;
      obs_sys_issue_opcode_q           <= 5'h0;
      obs_helper_issue_pc_q            <= 56'h0;
      obs_helper_issue_opcode_q        <= 5'h0;
      obs_sfu_issue_pc_q               <= 56'h0;
      obs_sfu_issue_opcode_q           <= 5'h0;
      obs_dma_sys_cobusy_cycles_q      <= 64'h0;
      obs_fetch_ar_stall_cycles_q      <= 64'h0;
      obs_sys_porta_lost_q             <= 64'h0;
      obs_sys_porta_lost_wr_q          <= 64'h0;
      obs_sys_porta_lost_abuf_q        <= 64'h0;
      obs_sys_porta_lost_wbuf_q        <= 64'h0;
      obs_sys_porta_lost_accum_q       <= 64'h0;
      obs_sys_porta_lost_preclear_q    <= 64'h0;
      obs_sys_porta_lost_drain_q       <= 64'h0;
      obs_dma_sys_coaccess_same_buf_q  <= 64'h0;
      obs_dma_sys_coaccess_diff_buf_q  <= 64'h0;
      obs_sys_a_abuf_cycles_q          <= 64'h0;
      obs_dma_a_abuf_cycles_q          <= 64'h0;
    end else if (start && !obs_run_active_q && !done && !fault) begin
      obs_run_active_q                 <= 1'b1;
      obs_cycle_count_q                <= 64'h0;
      obs_retired_insn_count_q         <= 64'h0;
      obs_sync_wait_dma_cycles_q       <= 64'h0;
      obs_sync_wait_sys_cycles_q       <= 64'h0;
      obs_sync_wait_sfu_cycles_q       <= 64'h0;
      obs_dma_burst_count_q            <= 64'h0;
      obs_dma_beat_count_q             <= 64'h0;
      obs_helper_busy_cycles_q         <= 64'h0;
      obs_sfu_busy_cycles_q            <= 64'h0;
      obs_sys_busy_cycles_q            <= 64'h0;
      obs_fault_valid_q                <= 1'b0;
      obs_fault_pc_q                   <= 56'h0;
      obs_fault_opcode_q               <= 5'h0;
      obs_fault_opcode_valid_q         <= 1'b0;
      obs_fault_source_q               <= 3'(OBS_FAULT_SRC_NONE);
      obs_fault_code_q                 <= 4'(FAULT_NONE);
      obs_forbidden_overlap_violation_q <= 1'b0;
      obs_dma_issue_pc_q               <= 56'h0;
      obs_dma_issue_opcode_q           <= 5'h0;
      obs_sys_issue_pc_q               <= 56'h0;
      obs_sys_issue_opcode_q           <= 5'h0;
      obs_helper_issue_pc_q            <= 56'h0;
      obs_helper_issue_opcode_q        <= 5'h0;
      obs_sfu_issue_pc_q               <= 56'h0;
      obs_sfu_issue_opcode_q           <= 5'h0;
      obs_dma_sys_cobusy_cycles_q      <= 64'h0;
      obs_fetch_ar_stall_cycles_q      <= 64'h0;
      obs_sys_porta_lost_q             <= 64'h0;
      obs_sys_porta_lost_wr_q          <= 64'h0;
      obs_sys_porta_lost_abuf_q        <= 64'h0;
      obs_sys_porta_lost_wbuf_q        <= 64'h0;
      obs_sys_porta_lost_accum_q       <= 64'h0;
      obs_sys_porta_lost_preclear_q    <= 64'h0;
      obs_sys_porta_lost_drain_q       <= 64'h0;
      obs_dma_sys_coaccess_same_buf_q  <= 64'h0;
      obs_dma_sys_coaccess_diff_buf_q  <= 64'h0;
      obs_sys_a_abuf_cycles_q          <= 64'h0;
      obs_dma_a_abuf_cycles_q          <= 64'h0;
    end else begin
      if (obs_run_active_q) begin
        obs_cycle_count_q <= obs_cycle_count_q + 64'd1;

        if (obs_sync_wait_dma_w)
          obs_sync_wait_dma_cycles_q <= obs_sync_wait_dma_cycles_q + 64'd1;
        if (obs_sync_wait_sys_w)
          obs_sync_wait_sys_cycles_q <= obs_sync_wait_sys_cycles_q + 64'd1;
        if (obs_sync_wait_sfu_w)
          obs_sync_wait_sfu_cycles_q <= obs_sync_wait_sfu_cycles_q + 64'd1;
        if (helper_busy)
          obs_helper_busy_cycles_q <= obs_helper_busy_cycles_q + 64'd1;
        if (sfu_busy)
          obs_sfu_busy_cycles_q <= obs_sfu_busy_cycles_q + 64'd1;
        if (sys_busy)
          obs_sys_busy_cycles_q <= obs_sys_busy_cycles_q + 64'd1;

        // DMA || Systolic is the one legal concurrency, so this is the
        // denominator against which a Port-A loss count means anything.
        if (dma_busy && sys_busy)
          obs_dma_sys_cobusy_cycles_q <= obs_dma_sys_cobusy_cycles_q + 64'd1;

        // T0.2: the fetch unit wants the shared read port but the AR arbiter
        // denies it (a read is in flight or the DMA outranks it). Dispatch is
        // stalled in S_FETCH these cycles — the fetch/DMA contention the T2
        // prefetch buffer would remove.
        if (fetch_ar_valid && !fetch_ar_ready)
          obs_fetch_ar_stall_cycles_q <= obs_fetch_ar_stall_cycles_q + 64'd1;

        if (obs_sys_porta_lost_w) begin
          obs_sys_porta_lost_q <= obs_sys_porta_lost_q + 64'd1;
          if (sys_sram_a_we)
            obs_sys_porta_lost_wr_q <= obs_sys_porta_lost_wr_q + 64'd1;
          if (sys_sram_a_buf == BUF_ABUF)
            obs_sys_porta_lost_abuf_q <= obs_sys_porta_lost_abuf_q + 64'd1;
          else if (sys_sram_a_buf == BUF_WBUF)
            obs_sys_porta_lost_wbuf_q <= obs_sys_porta_lost_wbuf_q + 64'd1;
          else if (sys_sram_a_buf == BUF_ACCUM)
            obs_sys_porta_lost_accum_q <= obs_sys_porta_lost_accum_q + 64'd1;
          // Harmless (zeros that get overwritten) vs corrupting (a real result).
          if (sys_a_preclear_w)
            obs_sys_porta_lost_preclear_q <= obs_sys_porta_lost_preclear_q + 64'd1;
          else if (sys_sram_a_we)
            obs_sys_porta_lost_drain_q <= obs_sys_porta_lost_drain_q + 64'd1;
        end

        // THE BUS-SPLIT AUDIT. same_buf is the number that decides the design:
        // it is the contention a per-buffer Port-A fan-out CANNOT resolve.
        if (obs_dma_sys_coaccess_w) begin
          if (sys_sram_a_buf == dma_sram_buf)
            obs_dma_sys_coaccess_same_buf_q <= obs_dma_sys_coaccess_same_buf_q + 64'd1;
          else
            obs_dma_sys_coaccess_diff_buf_q <= obs_dma_sys_coaccess_diff_buf_q + 64'd1;
        end

        // Marginals — proves the same_buf==0 above is a real disjointness result
        // and not a blind counter. See the declaration comment.
        if (sys_sram_a_en && (sys_sram_a_buf == BUF_ABUF))
          obs_sys_a_abuf_cycles_q <= obs_sys_a_abuf_cycles_q + 64'd1;
        if (dma_sram_en && (dma_sram_buf == BUF_ABUF))
          obs_dma_a_abuf_cycles_q <= obs_dma_a_abuf_cycles_q + 64'd1;
      end

      if (obs_retire_pulse_w)
        obs_retired_insn_count_q <= obs_retired_insn_count_q + 64'd1;

      if (obs_dma_burst_fire_w)
        obs_dma_burst_count_q <= obs_dma_burst_count_q + 64'd1;

      if (obs_dma_beat_fire_w)
        obs_dma_beat_count_q <= obs_dma_beat_count_q + 64'd1;

      if (dma_dispatch || stream_start) begin
        obs_dma_issue_pc_q     <= pc;
        obs_dma_issue_opcode_q <= insn.opcode;
      end

      if (sys_dispatch) begin
        obs_sys_issue_pc_q     <= pc;
        obs_sys_issue_opcode_q <= insn.opcode;
      end

      if (helper_dispatch) begin
        obs_helper_issue_pc_q     <= pc;
        obs_helper_issue_opcode_q <= insn.opcode;
      end

      if (sfu_dispatch) begin
        obs_sfu_issue_pc_q     <= pc;
        obs_sfu_issue_opcode_q <= insn.opcode;
      end

      if (gemv_busy && (array_busy || (dma_busy && !obs_key_prefetch_q)))
        obs_forbidden_overlap_violation_q <= 1'b1;
      if (helper_busy && (dma_busy || sys_busy || sfu_busy))
        obs_forbidden_overlap_violation_q <= 1'b1;
      if (sfu_busy && (dma_busy || sys_busy || helper_busy))
        obs_forbidden_overlap_violation_q <= 1'b1;
      // Scale-reg write-port contention: control SET_SCALE vs SFU 0x1F
      // write-back. The priority mux drops SET_SCALE if both fire; the
      // toolchain's SYNC(0b100) after 0x1F is supposed to make this
      // impossible. Flag it so the assumption is verifiable, not hoped.
      if (scale_we && sfu_scale_we_w)
        obs_forbidden_overlap_violation_q <= 1'b1;

      if (!obs_fault_valid_q) begin
        if (obs_ctrl_fault_pulse_w) begin
          obs_fault_valid_q        <= 1'b1;
          obs_fault_pc_q           <= obs_ctrl_fault_pc_w;
          obs_fault_opcode_q       <= obs_ctrl_fault_opcode_w;
          obs_fault_opcode_valid_q <= 1'b1;
          obs_fault_source_q       <= 3'(OBS_FAULT_SRC_CONTROL);
          obs_fault_code_q         <= obs_ctrl_fault_code_w;
        end else if (fetch_fault_w) begin
          obs_fault_valid_q        <= 1'b1;
          obs_fault_pc_q           <= pc;
          obs_fault_opcode_q       <= 5'h0;
          obs_fault_opcode_valid_q <= 1'b0;
          obs_fault_source_q       <= 3'(OBS_FAULT_SRC_FETCH);
          obs_fault_code_q         <= fetch_fault_code_w;
        end else if (dma_fault_w) begin
          obs_fault_valid_q        <= 1'b1;
          obs_fault_pc_q           <= obs_dma_issue_pc_q;
          obs_fault_opcode_q       <= obs_dma_issue_opcode_q;
          obs_fault_opcode_valid_q <= 1'b1;
          obs_fault_source_q       <= 3'(OBS_FAULT_SRC_DMA);
          obs_fault_code_q         <= dma_fault_code_w;
        end else if (helper_fault_w) begin
          obs_fault_valid_q        <= 1'b1;
          obs_fault_pc_q           <= obs_helper_issue_pc_q;
          obs_fault_opcode_q       <= obs_helper_issue_opcode_q;
          obs_fault_opcode_valid_q <= 1'b1;
          obs_fault_source_q       <= 3'(OBS_FAULT_SRC_HELPER);
          obs_fault_code_q         <= helper_fault_code_w;
        end else if (sfu_fault_w) begin
          obs_fault_valid_q        <= 1'b1;
          obs_fault_pc_q           <= obs_sfu_issue_pc_q;
          obs_fault_opcode_q       <= obs_sfu_issue_opcode_q;
          obs_fault_opcode_valid_q <= 1'b1;
          obs_fault_source_q       <= 3'(OBS_FAULT_SRC_SFU);
          obs_fault_code_q         <= sfu_fault_code_w;
        end else if (sys_sram_fault_now || sys_sram_fault_latched) begin
          obs_fault_valid_q        <= 1'b1;
          obs_fault_pc_q           <= obs_sys_issue_pc_q;
          obs_fault_opcode_q       <= obs_sys_issue_opcode_q;
          obs_fault_opcode_valid_q <= 1'b1;
          obs_fault_source_q       <= 3'(OBS_FAULT_SRC_SRAM);
          obs_fault_code_q         <= 4'(FAULT_SRAM_OOB);
        end
      end

      if (obs_run_active_q && obs_terminal_event_w)
        obs_run_active_q <= 1'b0;
    end
  end

  // =========================================================================
  // Instruction register.
  // Fetch and decode are separated by one register so the control FSM sees a
  // stable decoded instruction for the whole ISSUE cycle.
  // =========================================================================
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n)
      insn_data_q <= 64'h0;
    else if (insn_valid_w)
      insn_data_q <= insn_data_w;
  end

  // =========================================================================
  // Submodule instantiation
  // =========================================================================

  fetch_unit #(.FETCH_BUFFER_ENABLE(FETCH_BUFFER_ENABLE)) u_fetch (
    .clk            (clk),
    .rst_n          (rst_n),
    .pc             (pc),
    .fetch_req      (fetch_req),
    .invalidate     (fetch_invalidate_w),
    .insn_valid     (insn_valid_w),
    .insn_data      (insn_data_w),
    .fetch_fault    (fetch_fault_w),
    .fetch_fault_code(fetch_fault_code_w),
    .m_axi_ar_addr  (fetch_ar_addr),
    .m_axi_ar_valid (fetch_ar_valid),
    /* verilator lint_off PINCONNECTEMPTY */
    .m_axi_ar_len   (),                // always 0; mux uses dma_ar_len / 0
    .m_axi_ar_size  (),                // always 3'b100; fixed in mux
    .m_axi_ar_burst (),                // always 2'b01; fixed in mux
    /* verilator lint_on PINCONNECTEMPTY */
    .m_axi_ar_ready (fetch_ar_ready),
    .m_axi_r_data   (m_axi_r_data),
    .m_axi_r_resp   (m_axi_r_resp),
    .m_axi_r_valid  (fetch_r_valid),
    .m_axi_r_last   (m_axi_r_last),
    .m_axi_r_ready  (fetch_r_ready)
  );

  decode_unit u_decode (
    .insn_data (insn_data_q),
    .insn      (insn)
  );

  control_unit #(
    .SYS_DMA_OVERLAP(SYS_DMA_OVERLAP),
    .GEMV_ENABLE    (GEMV_ENABLE),
    .STREAM_GEMV_ENABLE(STREAM_GEMV_ENABLE)
  ) u_ctrl (
    .clk            (clk),
    .rst_n          (rst_n),
    .start          (start),
    .pc             (pc),
    .fetch_req      (fetch_req),
    .insn_valid     (insn_valid_w),
    .insn           (insn),
    .scale_we       (scale_we),
    .scale_waddr    (scale_waddr),
    .scale_wdata    (scale_wdata),
    .addr_lo_we     (addr_lo_we),
    .addr_hi_we     (addr_hi_we),
    .addr_wsel      (addr_wsel),
    .addr_imm28     (addr_imm28),
    .tile_we        (tile_we),
    .tile_m_in      (tile_m_in),
    .tile_n_in      (tile_n_in),
    .tile_k_in      (tile_k_in),
    .m_exact_in     (m_exact_in),
    .attn_we        (attn_we),
    .attn_query_row_base_in(attn_query_row_base_in),
    .attn_valid_kv_len_in  (attn_valid_kv_len_in),
    .attn_mode_in          (attn_mode_in),
    .tile_valid     (tile_valid),
    .tile_n         (tile_n),
    .tile_k         (tile_k),
    .attn_valid     (attn_valid),
    .attn_valid_kv_len(attn_valid_kv_len),
    .attn_mode      (attn_mode),
    .dma_dispatch   (dma_dispatch),
    .sys_dispatch   (sys_dispatch),
    .sfu_dispatch   (sfu_dispatch),
    .helper_dispatch(helper_dispatch),
    // A fused stream reserves both resources until the last result write.
    .dma_busy       (dma_busy || stream_busy),
    .stream_addr_aligned(addr_rdata[3:0] == 0),
    .stream_beats   (stream_beats),
    .sys_busy       (sys_busy),
    .gemv_busy      (gemv_busy),
    .sfu_busy       (sfu_busy),
    .helper_busy    (helper_busy),
    .ext_fault      (ext_fault_w),
    .ext_fault_code (ext_fault_code_w),
    .done           (done),
    .fault          (fault),
    .fault_code     (fault_code),
    .obs_retire_pulse    (obs_retire_pulse_w),
    .obs_retire_pc       (obs_retire_pc_w),
    .obs_retire_opcode   (obs_retire_opcode_w),
    .obs_ctrl_fault_pulse(obs_ctrl_fault_pulse_w),
    .obs_ctrl_fault_code (obs_ctrl_fault_code_w),
    .obs_ctrl_fault_pc   (obs_ctrl_fault_pc_w),
    .obs_ctrl_fault_opcode(obs_ctrl_fault_opcode_w),
    .obs_sync_wait_dma   (obs_sync_wait_dma_w),
    .obs_sync_wait_sys   (obs_sync_wait_sys_w),
    .obs_sync_wait_sfu   (obs_sync_wait_sfu_w)
  );

  register_file u_regfile (
    .clk          (clk),
    .rst_n        (rst_n),
    // Scale-reg write port: SFU (MAX_ABS_REDUCE_FP32 0x1F) takes priority
    // over control's SET_SCALE. The toolchain emits SYNC(0b100) after 0x1F,
    // so SET_SCALE is never issued concurrent with an in-flight 0x1F. That
    // assumption is made verifiable: obs_forbidden_overlap_violation_q is
    // raised on (scale_we && sfu_scale_we_w) — if it ever trips, the
    // toolchain serialization is broken, not silently masked by this mux.
    .scale_we     (sfu_scale_we_w ? 1'b1              : scale_we),
    .scale_waddr  (sfu_scale_we_w ? sfu_scale_waddr_w : scale_waddr),
    .scale_wdata  (sfu_scale_we_w ? sfu_scale_wdata_w : scale_wdata),
    .scale_raddr0 (insn.sreg),
    .scale_rdata0 (scale_rdata0),
    .scale_raddr1 (insn.sreg + 4'd1),
    .scale_rdata1 (scale_rdata1),
    .scale_raddr2 (insn.sreg + 4'd2),
    .scale_rdata2 (scale_rdata2),
    .scale_raddr3 (insn.sreg + 4'd3),
    .scale_rdata3 (scale_rdata3),
    .addr_lo_we   (addr_lo_we),
    .addr_hi_we   (addr_hi_we),
    .addr_wsel    (addr_wsel),
    .addr_imm28   (addr_imm28),
    .addr_rsel    ((STREAM_GEMV_ENABLE && insn.stream_gemv) ? 2'd0 : insn.m_addr_reg),
    .addr_rdata   (addr_rdata),
    .tile_we      (tile_we),
    .tile_m_in    (tile_m_in),
    .tile_n_in    (tile_n_in),
    .tile_k_in    (tile_k_in),
    .m_exact_in   (m_exact_in),
    .attn_we      (attn_we),
    .attn_query_row_base_in(attn_query_row_base_in),
    .attn_valid_kv_len_in  (attn_valid_kv_len_in),
    .attn_mode_in          (attn_mode_in),
    .tile_m       (tile_m),
    .tile_n       (tile_n),
    .tile_k       (tile_k),
    .m_exact      (m_exact),
    .tile_valid   (tile_valid),
    .attn_valid   (attn_valid),
    .attn_query_row_base(attn_query_row_base),
    .attn_valid_kv_len  (attn_valid_kv_len),
    .attn_mode          (attn_mode)
  );

  blocking_helper_engine #(
    .HELPER_SYNTH_MODE(HELPER_SYNTH_MODE)
  ) u_helper (
    .clk            (clk),
    .rst_n          (rst_n),
    .dispatch       (helper_dispatch),
    .opcode         (insn.opcode),
    .src1_buf       (helper_src1_buf_w),
    .src1_off       (helper_src1_off_w),
    .src2_buf       (helper_src2_buf_w),
    .src2_off       (helper_src2_off_w),
    .dst_buf        (helper_dst_buf_w),
    .dst_off        (helper_dst_off_w),
    .sreg           (insn.sreg),
    .b_length       (insn.b_length),
    .b_src_rows     (insn.b_src_rows),
    .b_transpose    (insn.b_transpose),
    .tile_m         (tile_m),
    .tile_n         (tile_n),
    .scale0_data    (scale_rdata0),
    .scale1_data    (scale_rdata1),
    .helper_busy       (helper_busy),
    .helper_fault      (helper_fault_w),
    .helper_fault_code (helper_fault_code_w),
    .sram_a_en      (helper_sram_a_en),
    .sram_a_we      (helper_sram_a_we),
    .sram_a_buf     (helper_sram_a_buf),
    .sram_a_row     (helper_sram_a_row),
    .sram_a_wdata   (helper_sram_a_wdata),
    .sram_a_rdata   (helper_sram_a_rdata),
    .sram_a_fault   (helper_sram_a_en & sram_a_fault),
    .sram_b_en      (helper_sram_b_en),
    .sram_b_buf     (helper_sram_b_buf),
    .sram_b_row     (helper_sram_b_row),
    .sram_b_rdata   (helper_sram_b_rdata),
    .sram_b_fault   (helper_sram_b_en & sram_b_fault)
  );

  sfu_engine #(
    .SFU_SYNTH_MODE(SFU_SYNTH_MODE)
  ) u_sfu (
    .clk            (clk),
    .rst_n          (rst_n),
    .dispatch       (sfu_dispatch),
    .opcode         (insn.opcode),
    .src1_buf       (insn.src1_buf),
    .src1_off       (insn.src1_off),
    .src2_buf       (insn.src2_buf),
    .src2_off       (insn.src2_off),
    .dst_buf        (insn.dst_buf),
    .dst_off        (insn.dst_off),
    .sreg           (insn.sreg),
    .tile_m         (tile_m),
    .tile_n         (tile_n),
    .tile_k         (tile_k),
    .m_exact        (m_exact),
    .attn_valid     (attn_valid),
    .attn_query_row_base(attn_query_row_base),
    .attn_valid_kv_len  (attn_valid_kv_len),
    .attn_mode          (attn_mode),
    .scale0_data    (scale_rdata0),
    .scale1_data    (scale_rdata1),
    .scale2_data    (scale_rdata2),
    .scale3_data    (scale_rdata3),
    .sfu_busy       (sfu_busy),
    .sfu_fault      (sfu_fault_w),
    .sfu_fault_code (sfu_fault_code_w),
    .sram_a_en      (sfu_sram_a_en),
    .sram_a_we      (sfu_sram_a_we),
    .sram_a_buf     (sfu_sram_a_buf),
    .sram_a_row     (sfu_sram_a_row),
    .sram_a_wdata   (sfu_sram_a_wdata),
    .sram_a_fault   (sfu_sram_a_en & sram_a_fault),
    .sram_b_en      (sfu_sram_b_en),
    .sram_b_buf     (sfu_sram_b_buf),
    .sram_b_row     (sfu_sram_b_row),
    .sram_b_rdata   (sfu_sram_b_rdata),
    .sram_b_fault   (sfu_sram_b_en & sram_b_fault),
    .sfu_scale_we   (sfu_scale_we_w),
    .sfu_scale_waddr(sfu_scale_waddr_w),
    .sfu_scale_wdata(sfu_scale_wdata_w)
  );

  // Reuse the LOAD burst, page and fault machinery. The zero-based
  // virtual WBUF span bounds the transfer. Its validated data beats go
  // exclusively to the streaming unit, without an actual Port A write.
  assign dma_sram_en = dma_transfer_en && !stream_busy;
  assign stream_beat = dma_transfer_en && stream_busy;
  dma_engine #(
    .DRAM_SIZE       (DRAM_SIZE)
  ) u_dma (
    .clk             (clk),
    .rst_n           (rst_n),
    // Dispatch
    .dispatch        (dma_dispatch || stream_start),
    .is_store        (dma_is_store),
    .buf_id          (stream_start ? BUF_WBUF : insn.m_buf_id),
    .sram_off        (stream_start ? 16'd0 : insn.m_sram_off),
    .xfer_len        (dma_length),
    .base_addr       (addr_rdata),
    .dram_off        (dma_offset),
    .is_transpose    (!stream_start && insn.m_transpose),
    .cols_log2       (insn.m_cols_log2),
    // Status
    .dma_busy        (dma_busy),
    .dma_rd_busy     (dma_rd_busy),
    .dma_fault       (dma_fault_w),
    .dma_fault_code  (dma_fault_code_w),
    // SRAM Port A
    .sram_en         (dma_transfer_en),
    .sram_we         (dma_sram_we),
    .sram_buf        (dma_sram_buf),
    .sram_row        (dma_sram_row),
    .sram_wdata      (dma_sram_wdata),
    .sram_rdata      (dma_sram_rdata),
    .sram_fault      (dma_sram_fault_w),
    // AXI read
    .dma_ar_addr     (dma_ar_addr),
    .dma_ar_len      (dma_ar_len),
    .dma_ar_valid    (dma_ar_valid),
    .dma_ar_ready    (dma_ar_ready),
    .dma_r_data      (m_axi_r_data),
    .dma_r_resp      (m_axi_r_resp),
    .dma_r_valid     (dma_r_valid),
    .dma_r_last      (m_axi_r_last),
    .dma_r_ready     (dma_r_ready),
    // AXI write
    .dma_aw_addr     (m_axi_aw_addr),
    .dma_aw_len      (m_axi_aw_len),
    .dma_aw_valid    (m_axi_aw_valid),
    .dma_aw_ready    (m_axi_aw_ready),
    .dma_w_data      (m_axi_w_data),
    .dma_w_strb      (m_axi_w_strb),
    .dma_w_valid     (m_axi_w_valid),
    .dma_w_last      (m_axi_w_last),
    .dma_w_ready     (m_axi_w_ready),
    .dma_b_resp      (m_axi_b_resp),
    .dma_b_valid     (m_axi_b_valid),
    .dma_b_ready     (m_axi_b_ready)
  );

  // MATMUL shares one issue slot, one SYNC bit and the existing SRAM ports.
  // Select the owner by its latched busy state, never by the current opcode.
  logic array_a_en, array_a_we, array_b_en, array_w_en, array_step;
  logic [1:0] array_a_buf, array_b_buf;
  logic [15:0] array_a_row, array_b_row, array_w_row;
  logic [127:0] array_a_wdata;
  logic [2:0] array_phase, gemv_phase;
  logic gemv_read, gemv_write;
  logic [15:0] gemv_query_row, gemv_key_row, gemv_score_row;
  logic [127:0] gemv_score_data;

  logic stream_read, stream_write;
  logic [15:0] stream_act_row, stream_dst_row;
  logic [127:0] stream_result;
  logic [2:0] stream_phase;
  if (STREAM_GEMV_ENABLE) begin : g_stream
    stream_gemv u_stream (
      .clk(clk), .rst_n(rst_n), .dispatch(stream_start), .dma_fault(dma_fault_w),
      .tile_n(tile_n[5:0]), .beats(stream_beats),
      .act_base(insn.src1_off), .dst_base(insn.dst_off),
      .weight_valid(stream_beat), .weight_data(dma_sram_wdata),
      .busy(stream_busy), .act_read(stream_read), .act_row(stream_act_row),
      .act_data(sys_sram_b_rdata), .write_en(stream_write),
      .dst_row(stream_dst_row), .dst_data(stream_result), .phase(stream_phase)
    );
  end else begin : g_no_stream
    assign stream_busy = 0;
    assign stream_read = 0;
    assign stream_write = 0;
    assign stream_act_row = 0;
    assign stream_dst_row = 0;
    assign stream_result = 0;
    assign stream_phase = 0;
  end

  assign sys_busy = array_busy || gemv_busy || stream_busy;
  assign sys_sram_a_en    = stream_busy ? stream_write : gemv_busy ? gemv_write : array_a_en;
  assign sys_sram_a_we    = stream_busy ? stream_write : gemv_busy ? gemv_write : array_a_we;
  assign sys_sram_a_buf   = (stream_busy || gemv_busy) ? BUF_ACCUM       : array_a_buf;
  assign sys_sram_a_row   = stream_busy ? stream_dst_row : gemv_busy ? gemv_score_row  : array_a_row;
  assign sys_sram_a_wdata = stream_busy ? stream_result : gemv_busy ? gemv_score_data : array_a_wdata;
  assign sys_sram_b_en    = stream_busy ? stream_read : gemv_busy ? gemv_read : array_b_en;
  assign sys_sram_b_buf   = (stream_busy || gemv_busy) ? BUF_ABUF        : array_b_buf;
  assign sys_sram_b_row   = stream_busy ? stream_act_row : gemv_busy ? gemv_query_row  : array_b_row;
  assign sys_sram_w_en    = gemv_busy ? gemv_read       : array_w_en;
  assign sys_sram_w_row   = gemv_busy ? gemv_key_row    : array_w_row;
  assign sys_obs_phase_w  = stream_busy ? stream_phase : gemv_busy ? gemv_phase      : array_phase;
  assign sys_obs_step_enable_w = stream_busy ? ((stream_phase == 2) || (stream_phase == 4)) :
                                 gemv_busy ? ((gemv_phase == 2) || (gemv_phase == 4))
                                           : array_step;

  if (GEMV_ENABLE) begin : g_gemv
    gemv_controller u_gemv (
      .clk        (clk),
      .rst_n      (rst_n),
      .dispatch   (sys_dispatch && insn.gemv),
      .tile_n     (tile_n[5:0]),
      .tile_k     (tile_k[1:0]),
      .query_base (insn.src1_off),
      .key_base   (insn.src2_off),
      .score_base (insn.dst_off),
      .busy       (gemv_busy),
      .read_en    (gemv_read),
      .query_row  (gemv_query_row),
      .key_row    (gemv_key_row),
      .query_data (sys_sram_b_rdata),
      .key_data   (sys_sram_w_rdata),
      .write_en   (gemv_write),
      .score_row  (gemv_score_row),
      .score_data (gemv_score_data),
      .obs_phase  (gemv_phase)
    );
  end else begin : g_no_gemv
    assign gemv_busy       = 1'b0;
    assign gemv_read       = 1'b0;
    assign gemv_write      = 1'b0;
    assign gemv_query_row  = '0;
    assign gemv_key_row    = '0;
    assign gemv_score_row  = '0;
    assign gemv_score_data = '0;
    assign gemv_phase      = '0;
  end

  systolic_controller #(
    .SYSTOLIC_ARCH_MODE(SYSTOLIC_ARCH_MODE)
  ) u_systolic (
    .clk             (clk),
    .rst_n           (rst_n),
    .dispatch        (sys_dispatch && !insn.gemv && !insn.stream_gemv),
    .tile_m          (tile_m),
    .tile_n          (tile_n),
    .tile_k          (tile_k),
    .src1_buf        (insn.src1_buf),
    .src1_off        (insn.src1_off),
    .src2_buf        (insn.src2_buf),
    .src2_off        (insn.src2_off),
    .dst_buf         (insn.dst_buf),
    .dst_off         (insn.dst_off),
    .flags_accumulate(insn.flags),
    .sys_busy        (array_busy),
    .sram_a_en       (array_a_en),
    .sram_a_we       (array_a_we),
    .sram_a_buf      (array_a_buf),
    .sram_a_row      (array_a_row),
    .sram_a_wdata    (array_a_wdata),
    .sram_a_rdata    (sys_sram_a_rdata),
    .sram_b_en       (array_b_en),
    .sram_b_buf      (array_b_buf),
    .sram_b_row      (array_b_row),
    .sram_b_rdata    (sys_sram_b_rdata),
    .sram_w_en       (array_w_en),
    .sram_w_row      (array_w_row),
    .sram_w_rdata    (sys_sram_w_rdata),
    .obs_a_preclear  (sys_a_preclear_w),
    .obs_phase       (array_phase),
    .obs_step_enable (array_step)
  );

  sram_subsystem u_sram (
    .clk     (clk),
    .rst_n   (rst_n),
    // Port A: helper / SFU / DMA (arbitrated). The systolic is NO LONGER here —
    // it has its own channel below, so a DMA weight prefetch bound for WBUF can
    // no longer steal an ACCUM drain write bound for a different macro.
    .a_en    (sram_a_en),
    .a_we    (sram_a_we),
    .a_buf   (sram_a_buf),
    .a_row   (sram_a_row),
    .a_wdata (sram_a_wdata),
    .a_rdata (sram_a_rdata),
    .a_fault (sram_a_fault),
    // Port S: the systolic's own Port-A-class channel (the bus split).
    .s_en        (sys_sram_a_en),
    .s_we        (sys_sram_a_we),
    .s_buf       (sys_sram_a_buf),
    .s_row       (sys_sram_a_row),
    .s_wdata     (sys_sram_a_wdata),
    .s_rdata     (sys_sram_a_rdata),
    .s_fault     (sram_s_fault),
    .s_collision (sram_s_collision),
    // Port B: systolic source reads
    .b_en    (sram_b_en),
    .b_buf   (sram_b_buf),
    .b_row   (sram_b_row),
    .b_rdata (sram_b_rdata),
    .b_fault (sram_b_fault),
    // Port W: systolic weight (src2==WBUF) reads, dedicated to WBUF.PortB
    .w_en    (sys_sram_w_en),
    .w_row   (sys_sram_w_row),
    .w_rdata (sys_sram_w_rdata),
    .w_fault (sram_w_fault)
  );

endmodule

`endif // TACCEL_TOP_SV
