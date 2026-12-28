`ifndef SYSTOLIC_CONTROLLER_SV
`define SYSTOLIC_CONTROLLER_SV

`include "taccel_pkg.sv"

// Systolic MATMUL controller.
//
// Responsibilities:
//   - latch one MATMUL instruction on dispatch
//   - walk the logical M/N/K tile grid one 16x16 systolic tile at a time
//   - stream src1/src2 rows into the array
//   - drain the 16x16 INT32 accumulator tile back to SRAM
//
// The controller is asynchronous from the main control FSM: control emits a
// one-cycle dispatch pulse, then later observes `sys_busy` dropping to know the
// operation has completed.

module systolic_controller
  import taccel_pkg::*;
#(
  parameter int SYSTOLIC_ARCH_MODE = SYS_MODE_DEFAULT
)
(
  input  logic                 clk,
  input  logic                 rst_n,
  input  logic                 dispatch,

  input  logic [9:0]           tile_m,
  input  logic [9:0]           tile_n,
  input  logic [9:0]           tile_k,

  input  logic [1:0]           src1_buf,
  input  logic [15:0]          src1_off,
  input  logic [1:0]           src2_buf,
  input  logic [15:0]          src2_off,
  input  logic [1:0]           dst_buf,
  input  logic [15:0]          dst_off,
  input  logic                 flags_accumulate,

  output logic                 sys_busy,

  // SRAM port A (read/write): src2 read and dst writeback
  output logic                 sram_a_en,
  output logic                 sram_a_we,
  output logic [1:0]           sram_a_buf,
  output logic [15:0]          sram_a_row,
  output logic [127:0]         sram_a_wdata,
  input  logic [127:0]         sram_a_rdata,

  // SRAM port B (read-only): src1 read
  output logic                 sram_b_en,
  output logic [1:0]           sram_b_buf,
  output logic [15:0]          sram_b_row,
  input  logic [127:0]         sram_b_rdata,

  // SRAM port W (read-only, WBUF-dedicated): src2 weight read when src2==WBUF.
  // Frees the shared Port A so the DMA engine can prefetch the next weight tile
  // into WBUF.PortA concurrently with this matmul. Attention matmuls (src2 in
  // ABUF) keep using the shared Port A path below.
  output logic                 sram_w_en,
  output logic [15:0]          sram_w_row,
  input  logic [127:0]         sram_w_rdata,

  // Observability only (drives no datapath): high while this controller's
  // shared-Port-A write is the ACCUM PRECLEAR (ST_DST_CLEAR_WR) rather than the
  // result DRAIN (ST_DRAIN_WR). taccel_top uses it to tell a HARMLESS dropped
  // write from a CORRUPTING one when the DMA outranks us on the shared bus: the
  // preclear only writes zeros that ST_DRAIN_WR later overwrites unconditionally,
  // but a dropped drain write loses a real accumulator result forever.
  output logic                 obs_a_preclear,
  // Mutually exclusive busy-phase classification; observation only.
  // 0 idle, 1 initial load/prime, 2 data feed, 3 K-boundary pause,
  // 4 final skew flush, 5 drain (including read-modify-write), 6 other.
  output logic [2:0]           obs_phase,
  output logic                 obs_step_enable
);

  assign obs_a_preclear = (state == ST_DST_CLEAR_WR);

  // READ_REQ issues synchronous SRAM reads, READ_USE consumes the returned rows
  // one cycle later, and DRAIN_WR writes the accumulated 16x16 tile back out as
  // 64 rows of 4xINT32 each.
  typedef enum logic [3:0] {
    ST_IDLE       = 4'd0,
    ST_INIT_TILE  = 4'd1,
    ST_READ_REQ   = 4'd2,
    ST_READ_USE   = 4'd3,
    ST_DRAIN_PREP = 4'd4,
    ST_DRAIN_WR   = 4'd5,
    ST_A_LOAD_REQ = 4'd6,
    ST_A_LOAD_LATCH = 4'd7,
    ST_DST_CLEAR_PREP = 4'd8,
    ST_DST_CLEAR_WR   = 4'd9,
    // #116: per-drain ACCUM read for the flags=1 (K-split accumulate)
    // read-modify-write. Only entered when flags_accumulate_q; the flags=0
    // path stays the single-cycle overwrite (byte-identical to pre-#116).
    ST_DRAIN_RD   = 4'd10,
    // Double-buffer boundary: latch the final prefetched A row and swap the
    // scratch buffer between K-tiles (1-cycle mesh-frozen pause).
    ST_PF_FINISH  = 4'd11
  } state_t;

  state_t state;

  logic [1:0]  src1_buf_q, src2_buf_q, dst_buf_q;
  logic [15:0] src1_off_q, src2_off_q, dst_off_q;
  logic        flags_accumulate_q;

  logic [10:0] m_tiles_q, n_tiles_q, k_tiles_q;
  logic [10:0] mtile_q, ntile_q, ktile_q;
  logic [5:0]  lane_q;
  logic [4:0]  a_load_row_q;
  logic [4:0]  drain_row_q;
  logic [1:0]  drain_grp_q;
  logic [31:0] dst_clear_row_idx_q;
  logic [31:0] dst_clear_total_rows_q;
  // Phase-3: packed 2D so yosys's built-in SV frontend can elaborate. All
  // accesses are [i][j] element-style (no row-slice ops) so the conversion
  // is value-semantic-equivalent. Originally `[0:15][0:15]` unpacked.
  // Double-buffered: [buf][row][col]. Streaming reads a_buf_sel_q; the next
  // K-tile's A-tile is prefetched into ~a_buf_sel_q during streaming (port B
  // is idle then) so the inter-K-tile A-load no longer stalls the mesh.
  logic [1:0][SYS_DIM-1:0][SYS_DIM-1:0][7:0] a_tile_scratch;
  logic a_buf_sel_q;

  // Row-major drain address tracking.
  // tile_drain_base_q = dst_off + mtile * n_tiles * 64 (advances by n_tiles*64 per M-tile).
  // drain_row_addr_q  = tile_drain_base_q + ntile*4 + drain_row*(n_tiles*4);
  //   advances by n_tiles*4 on each drain_row increment.
  // sram_a_row = drain_row_addr_q + drain_grp_q  (in ST_DRAIN_WR)
  logic [15:0] tile_drain_base_q;
  logic [15:0] drain_row_addr_q;

  logic step_en /* verilator public_flat_rd */;
  // #116: public_flat_rd forces Verilator to materialize this net so the
  // run_program debug headers (systolic_window_trace.h /
  // systolic_debug_artifacts.h) can backdoor-read it. The post-#116
  // clear_acc expression is simple enough that Verilator otherwise folds
  // it away. Pure Verilator pragma — no RTL/synthesis semantic change.
  logic clear_acc /* verilator public_flat_rd */;
  logic       inject_zero_data;
  logic       src2_is_wbuf;
  logic [15:0] lane_row_idx;
  logic [127:0] a_row_data_q, b_row_data_q;
  logic [SYS_DIM*SYS_DIM*32-1:0] acc_flat /* verilator public_flat_rd */;

  localparam int CHAIN_FLUSH_CYCLES = (2 * (SYS_DIM - 1));
  localparam int CHAIN_TOTAL_STEPS  = SYS_DIM + CHAIN_FLUSH_CYCLES;

  systolic_array #(
    .SYSTOLIC_ARCH_MODE(SYSTOLIC_ARCH_MODE)
  ) u_array (
    .clk      (clk),
    .rst_n    (rst_n),
    .step_en  (step_en),
    .clear_acc(clear_acc),
    .a_row_data(a_row_data_q),
    .b_row_data(b_row_data_q),
    .acc_flat (acc_flat)
  );

  function automatic logic [31:0] acc_at(
    input logic [4:0] r,
    input logic [4:0] c
  );
    int idx;
    begin
      idx = ((int'(r) * SYS_DIM) + int'(c)) * 32;
      acc_at = acc_flat[idx +: 32];
    end
  endfunction

  // Source SRAM is presented to MATMUL in compiler-visible row-major form:
  //   src1 = A[M,K] with K/16 row units per logical row
  //   src2 = B[K,N] with N/16 row units per logical row
  // The controller stages one 16x16 A tile locally, then streams its columns
  // into the array while reading the matching B rows directly from SRAM.
  logic [31:0] src1_row_units, src2_row_units;
  logic [31:0] src1_logical_row, src2_logical_row;
  logic [31:0] src1_load_row_addr, src2_stream_row_addr;
  logic [31:0] dispatch_m_tiles_w, dispatch_n_tiles_w, dispatch_clear_rows_w;
  logic        needs_dst_preclear_w;
  // Pipelined streaming: the SRAM read issued this cycle is for the NEXT
  // compute lane (read-ahead) while the array steps the CURRENT lane. In the
  // one-shot prime (ST_READ_REQ) the read is for lane_q itself (lane 0).
  // src2_logical_row is built from rd_lane_w so both the prime and the
  // in-loop read-ahead address the correct B row.
  logic [5:0]  rd_lane_w;
  assign obs_step_enable = step_en;
  always_comb begin
    case (state)
      ST_IDLE: obs_phase = 3'd0;
      ST_INIT_TILE, ST_A_LOAD_REQ, ST_A_LOAD_LATCH, ST_READ_REQ:
        obs_phase = 3'd1;
      ST_READ_USE: obs_phase = (lane_q < 6'(SYS_DIM)) ? 3'd2 : 3'd4;
      ST_PF_FINISH: obs_phase = 3'd3;
      ST_DRAIN_PREP, ST_DRAIN_RD, ST_DRAIN_WR: obs_phase = 3'd5;
      default: obs_phase = 3'd6;
    endcase
  end
  // A-load read-ahead: in ST_A_LOAD_LATCH the port-B read issued is for the
  // NEXT scratch row (a_load_row_q + 1) while the current row is being
  // latched. ST_A_LOAD_REQ is a one-shot prime reading row 0 itself.
  logic [4:0]  ld_row_w;
  // Prefetch (double-buffer) address: next K-tile's A row, row index = lane_q.
  logic [31:0] src1_pf_logical_row, src1_pf_row_addr;
  always_comb begin
    src1_row_units = {21'h0, k_tiles_q};
    src2_row_units = {21'h0, n_tiles_q};

    dispatch_m_tiles_w = {22'h0, tile_m} + 32'd1;
    dispatch_n_tiles_w = {22'h0, tile_n} + 32'd1;
    dispatch_clear_rows_w = (dispatch_m_tiles_w * dispatch_n_tiles_w) << 6;
    // The ACCUM preclear is dead work, and this is a proof rather than an
    // observation. It only ever ran when !flags_accumulate, and it wrote zeros
    // to dst_off + [0, m_tiles*n_tiles*64). The flags=0 drain is a pure
    // overwrite (no read-modify-write) at
    //   dst_off + mt*n_tiles*64 + 4*(nt + r*n_tiles) + g
    // over mt in [0,m_tiles), nt in [0,n_tiles), r in [0,16), g in [0,4) --
    // which enumerates exactly that same span, each row once. So every row the
    // preclear zeroed is unconditionally rewritten before the MATMUL retires:
    // its zeros are never observable, by any consumer, ever. (A consumer that
    // over-reads past the tile span is unaffected too -- the preclear never
    // covered the over-read region either.) The golden model has never
    // precleared at all.
    //
    // Removing it also drops ST_DST_CLEAR_WR, one of the systolic's three
    // shared-Port-A writers. See docs/phase0_measurement.md.
    needs_dst_preclear_w = 1'b0;

    rd_lane_w = (state == ST_READ_USE) ? (lane_q + 6'd1) : lane_q;
    ld_row_w  = (state == ST_A_LOAD_LATCH) ? (a_load_row_q + 5'd1) : a_load_row_q;

    src1_logical_row = ({21'h0, mtile_q} << 4) + {27'h0, ld_row_w};
    src2_logical_row = ({21'h0, ktile_q} << 4) + {26'h0, rd_lane_w};

    src1_load_row_addr = {16'h0, src1_off_q} + (src1_logical_row * src1_row_units) + {21'h0, ktile_q};
    src2_stream_row_addr = {16'h0, src2_off_q} + (src2_logical_row * src2_row_units) + {21'h0, ntile_q};

    src1_pf_logical_row = ({21'h0, mtile_q} << 4) + {26'h0, lane_q};
    src1_pf_row_addr = {16'h0, src1_off_q} + (src1_pf_logical_row * src1_row_units)
                     + {21'h0, (ktile_q + 11'd1)};
  end

  // Tile-walking FSM. One MATMUL dispatch can cover many logical 16x16 tiles
  // when CONFIG_TILE programmed M/N/K larger than zero.
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= ST_IDLE;
      src1_buf_q <= 2'b0;
      src2_buf_q <= 2'b0;
      dst_buf_q <= 2'b0;
      src1_off_q <= 16'h0;
      src2_off_q <= 16'h0;
      dst_off_q <= 16'h0;
      flags_accumulate_q <= 1'b0;
      m_tiles_q <= 11'd0;
      n_tiles_q <= 11'd0;
      k_tiles_q <= 11'd0;
      mtile_q <= 11'd0;
      ntile_q <= 11'd0;
      ktile_q <= 11'd0;
      lane_q <= 6'd0;
      a_load_row_q <= 5'd0;
      drain_row_q <= 5'd0;
      drain_grp_q <= 2'd0;
      dst_clear_row_idx_q <= 32'd0;
      dst_clear_total_rows_q <= 32'd0;
      tile_drain_base_q <= 16'h0;
      drain_row_addr_q <= 16'h0;
      a_buf_sel_q <= 1'b0;
      for (int buf_idx = 0; buf_idx < 2; buf_idx = buf_idx + 1)
        for (int row_idx = 0; row_idx < SYS_DIM; row_idx = row_idx + 1)
          for (int col_idx = 0; col_idx < SYS_DIM; col_idx = col_idx + 1)
            a_tile_scratch[buf_idx][row_idx][col_idx] <= 8'h0;
    end else begin
      case (state)
        ST_IDLE: begin
          if (dispatch) begin
            src1_buf_q <= src1_buf;
            src2_buf_q <= src2_buf;
            dst_buf_q <= dst_buf;
            src1_off_q <= src1_off;
            src2_off_q <= src2_off;
            dst_off_q <= dst_off;
            flags_accumulate_q <= flags_accumulate;
            tile_drain_base_q <= dst_off;
            m_tiles_q <= {1'b0, tile_m} + 11'd1;
            n_tiles_q <= {1'b0, tile_n} + 11'd1;
            k_tiles_q <= {1'b0, tile_k} + 11'd1;
            mtile_q <= 11'd0;
            ntile_q <= 11'd0;
            ktile_q <= 11'd0;
            lane_q <= 6'd0;
            a_load_row_q <= 5'd0;
            drain_row_q <= 5'd0;
            drain_grp_q <= 2'd0;
            dst_clear_row_idx_q <= 32'd0;
            dst_clear_total_rows_q <= dispatch_clear_rows_w;
            tile_drain_base_q <= dst_off;
            drain_row_addr_q <= dst_off;
            state <= needs_dst_preclear_w ? ST_DST_CLEAR_PREP : ST_INIT_TILE;
          end
        end

        ST_DST_CLEAR_PREP: begin
          dst_clear_row_idx_q <= 32'd0;
          if (dst_clear_total_rows_q == 32'd0)
            state <= ST_INIT_TILE;
          else
            state <= ST_DST_CLEAR_WR;
        end

        ST_DST_CLEAR_WR: begin
          if (dst_clear_row_idx_q + 32'd1 >= dst_clear_total_rows_q) begin
            dst_clear_row_idx_q <= 32'd0;
            state <= ST_INIT_TILE;
          end else begin
            dst_clear_row_idx_q <= dst_clear_row_idx_q + 32'd1;
          end
        end

        ST_INIT_TILE: begin
          lane_q <= 6'd0;
          a_load_row_q <= 5'd0;
          a_buf_sel_q <= 1'b0;   // initial blocking A-load fills buffer 0
          state <= ST_A_LOAD_REQ;
        end

        ST_A_LOAD_REQ: begin
          state <= ST_A_LOAD_LATCH;
        end

        ST_A_LOAD_LATCH: begin
          // Latch the row read in the previous cycle, and (via the read-ahead
          // issued this same cycle, ld_row_w = a_load_row_q+1) loop in place so
          // each row costs 1 cycle instead of the old REQ/LATCH pair. This is
          // the INITIAL (blocking) load for K-tile 0 into buffer a_buf_sel_q
          // (=0); subsequent K-tiles are prefetched into the other buffer.
          for (int col_idx = 0; col_idx < SYS_DIM; col_idx = col_idx + 1)
            a_tile_scratch[a_buf_sel_q][a_load_row_q[3:0]][col_idx] <= sram_b_rdata[(col_idx * 8) +: 8];

          if (a_load_row_q == 5'd15) begin
            lane_q <= 6'd0;
            state <= ST_READ_REQ;
          end else begin
            a_load_row_q <= a_load_row_q + 5'd1;
            state <= ST_A_LOAD_LATCH;
          end
        end

        ST_READ_REQ: begin
          state <= ST_READ_USE;
        end

        ST_READ_USE: begin
          // Double-buffer prefetch latch: the port-B read issued last cycle
          // (for next K-tile row lane_q-1) returns now; stash it in the
          // OTHER buffer. Only while prefetching (non-final K-tile) and once
          // a read has been issued (lane_q >= 1; row 15 is latched in
          // ST_PF_FINISH).
          if ((ktile_q + 11'd1 < k_tiles_q) && (lane_q != 6'd0)) begin
            for (int col_idx = 0; col_idx < SYS_DIM; col_idx = col_idx + 1)
              a_tile_scratch[~a_buf_sel_q][lane_q[3:0] - 4'd1][col_idx]
                <= sram_b_rdata[(col_idx * 8) +: 8];
          end

          if (ktile_q + 11'd1 < k_tiles_q) begin
            // Not the last K-tile: stream ONLY the 16 data lanes, WITHOUT the
            // 30 chained skew-flush lanes and WITHOUT stalling for an A-load
            // (the next tile's A is prefetched into the other buffer during
            // these 16 cycles). At lane 15 hop through ST_PF_FINISH to latch
            // the final prefetched row and swap buffers (1-cycle pause). The
            // mesh freezes (step_en=0) for that one cycle with this tile's
            // operands still in flight in the skew pipeline; the next tile's
            // lanes resume right behind them so each PE keeps accumulating its
            // aligned k. INT32 accumulation is order-independent under 2's-
            // complement wrap, so deferring the single skew-drain to the final
            // K-tile is byte-identical.
            if (int'(lane_q) == (SYS_DIM - 1)) begin
              lane_q       <= 6'd0;
              ktile_q      <= ktile_q + 11'd1;
              state        <= ST_PF_FINISH;
            end else begin
              lane_q <= lane_q + 6'd1;
              state  <= ST_READ_USE;
            end
          end else begin
            // Last K-tile: stream the 16 data lanes followed by the full skew
            // flush (chained: 30 zero-injection lanes), then drain the tile.
            if (int'(lane_q) == ((SYSTOLIC_ARCH_MODE == SYS_MODE_CHAINED) ? (CHAIN_TOTAL_STEPS - 1) : (SYS_DIM - 1))) begin
              lane_q      <= 6'd0;
              drain_row_q <= 5'd0;
              drain_grp_q <= 2'd0;
              state       <= ST_DRAIN_PREP;
            end else begin
              lane_q <= lane_q + 6'd1;
              state  <= ST_READ_USE;
            end
          end
        end

        ST_PF_FINISH: begin
          // Latch the final prefetched A row (row 15, issued in ST_READ_USE
          // at lane 15) into the prefetch buffer, then swap so streaming reads
          // it next cycle. The matching src2 (port A) prime read for the next
          // K-tile's lane 0 is issued combinationally this cycle.
          for (int col_idx = 0; col_idx < SYS_DIM; col_idx = col_idx + 1)
            a_tile_scratch[~a_buf_sel_q][4'd15][col_idx] <= sram_b_rdata[(col_idx * 8) +: 8];
          a_buf_sel_q <= ~a_buf_sel_q;
          state       <= ST_READ_USE;
        end

        ST_DRAIN_PREP: begin
          drain_row_addr_q <= tile_drain_base_q + ({5'h0, ntile_q} << 2);
          // #116: flags=1 inserts an ACCUM read cycle before each write.
          state <= flags_accumulate_q ? ST_DRAIN_RD : ST_DRAIN_WR;
        end

        // #116: read cycle for the flags=1 read-modify-write. Address is held
        // (drain_row_addr_q / drain_grp_q advance only in ST_DRAIN_WR), so the
        // value latched into sram_a_rdata next cycle is the ACCUM word
        // ST_DRAIN_WR is about to RMW. No counter advance here.
        ST_DRAIN_RD: state <= ST_DRAIN_WR;

        ST_DRAIN_WR: begin
          if (drain_grp_q == 2'd3) begin
            drain_grp_q <= 2'd0;
            if (drain_row_q == 5'd15) begin
              // Tile complete. Move to next n/m tile.
              ktile_q <= 11'd0;
              if (ntile_q + 11'd1 < n_tiles_q) begin
                ntile_q <= ntile_q + 11'd1;
                state <= ST_INIT_TILE;
              end else if (mtile_q + 11'd1 < m_tiles_q) begin
                mtile_q <= mtile_q + 11'd1;
                ntile_q <= 11'd0;
                tile_drain_base_q <= tile_drain_base_q + ({5'h0, n_tiles_q} << 6);
                state <= ST_INIT_TILE;
              end else begin
                state <= ST_IDLE;
              end
            end else begin
              drain_row_q <= drain_row_q + 5'd1;
              drain_row_addr_q <= drain_row_addr_q + ({5'h0, n_tiles_q} << 2);
              // #116: continue — flags=1 re-reads before the next write;
              // flags=0 stays in ST_DRAIN_WR (identical to pre-#116).
              state <= flags_accumulate_q ? ST_DRAIN_RD : ST_DRAIN_WR;
            end
          end else begin
            drain_grp_q <= drain_grp_q + 2'd1;
            state <= flags_accumulate_q ? ST_DRAIN_RD : ST_DRAIN_WR;
          end
        end

        default: state <= ST_IDLE;
      endcase
    end
  end

  // Drive SRAM and array control for the current state.
  always_comb begin
    sys_busy = (state != ST_IDLE);

    // During chained flush cycles, inject zeros so only in-flight operands
    // continue propagating through the PE mesh.
    inject_zero_data = (SYSTOLIC_ARCH_MODE == SYS_MODE_CHAINED)
                    && (int'(lane_q) >= SYS_DIM)
                    && ((state == ST_READ_REQ) || (state == ST_READ_USE));
    lane_row_idx = (SYSTOLIC_ARCH_MODE == SYS_MODE_CHAINED)
               ? {10'h0, lane_q[5:0]}
               : {10'h0, lane_q[5:0]};
    a_row_data_q = 128'h0;
    for (int row_idx = 0; row_idx < SYS_DIM; row_idx = row_idx + 1) begin
      if (!inject_zero_data && (lane_q < 6'd16))
        a_row_data_q[(row_idx * 8) +: 8] = a_tile_scratch[a_buf_sel_q][row_idx][lane_q[3:0]];
    end
    // Weight (src2) reads route to the dedicated W port when src2 is in WBUF
    // (the streamed FC/projection matmuls); attention matmuls (src2 in ABUF)
    // stay on the shared Port A. The array's b-operand row therefore comes from
    // sram_w_rdata for WBUF matmuls, sram_a_rdata otherwise.
    src2_is_wbuf = (src2_buf_q == BUF_WBUF);
    b_row_data_q = inject_zero_data ? 128'h0
                 : (src2_is_wbuf ? sram_w_rdata : sram_a_rdata);

    sram_a_en = 1'b0;
    sram_a_we = 1'b0;
    sram_a_buf = src2_buf_q;
    sram_a_row = 16'h0;
    sram_a_wdata = 128'h0;

    sram_w_en  = 1'b0;
    sram_w_row = 16'h0;

    sram_b_en = 1'b0;
    sram_b_buf = src1_buf_q;
    sram_b_row = 16'h0;

    step_en = 1'b0;
    // #116: clear the PE accumulators at the start of EVERY output tile,
    // independent of flags_accumulate_q. ST_INIT_TILE is entered once per
    // (m,n) output tile (the K-tile loop re-enters via ST_A_LOAD_REQ, never
    // ST_INIT_TILE), so per-output-tile K-accumulation is unaffected. K-split
    // accumulate (flags=1) now comes from the ST_DRAIN_WR read-modify-write
    // into ACCUM, NOT from PE-accumulator persistence across tiles (which was
    // correct only for a single 16x16 output tile — the latent multitile bug).
    clear_acc = (state == ST_INIT_TILE);

    case (state)
      ST_A_LOAD_REQ: begin
        // One-shot prime: read scratch row 0 (ld_row_w == a_load_row_q == 0).
        sram_b_en = 1'b1;
        sram_b_buf = src1_buf_q;
        sram_b_row = src1_load_row_addr[15:0];
      end

      ST_A_LOAD_LATCH: begin
        // Read-ahead for the next scratch row (ld_row_w == a_load_row_q + 1)
        // while latching the current one. Skip once the last row (15) is being
        // latched — there is no row 16 to fetch.
        if (ld_row_w <= 5'd15) begin
          sram_b_en = 1'b1;
          sram_b_buf = src1_buf_q;
          sram_b_row = src1_load_row_addr[15:0];
        end
      end

      ST_READ_REQ: begin
        // One-shot prime: issue the read for lane 0 (rd_lane_w == lane_q == 0).
        // Its row appears next cycle in ST_READ_USE. Only the real-data lanes
        // (rd_lane_w < SYS_DIM) read SRAM; chained flush lanes inject zeros.
        if (int'(rd_lane_w) < SYS_DIM) begin
          if (src2_is_wbuf) begin
            sram_w_en  = 1'b1;
            sram_w_row = src2_stream_row_addr[15:0];
          end else begin
            sram_a_en = 1'b1;
            sram_a_we = 1'b0;
            sram_a_buf = src2_buf_q;
            sram_a_row = src2_stream_row_addr[15:0];
          end
        end
      end

      ST_READ_USE: begin
        // Step the array with the CURRENT lane (lane_q) data — b_row_data_q is
        // sram_a_rdata, read in the previous cycle for this lane — AND issue
        // the read-ahead for the NEXT lane (rd_lane_w == lane_q + 1) so its
        // data is ready next cycle. Collapses the old 2-cycle REQ/USE pair to
        // 1 cycle/lane. Bit-exact: the array sees the identical per-lane
        // (a_row_data, b_row_data, step_en) sequence.
        step_en = 1'b1;
        if (int'(rd_lane_w) < SYS_DIM) begin
          if (src2_is_wbuf) begin
            sram_w_en  = 1'b1;
            sram_w_row = src2_stream_row_addr[15:0];
          end else begin
            sram_a_en = 1'b1;
            sram_a_we = 1'b0;
            sram_a_buf = src2_buf_q;
            sram_a_row = src2_stream_row_addr[15:0];
          end
        end
        // Concurrent double-buffer prefetch on the idle port B: read the next
        // K-tile's A row (row index = lane_q) into ~a_buf_sel_q. Its data is
        // latched next cycle (ST_READ_USE lane+1, or ST_PF_FINISH for row 15).
        if (ktile_q + 11'd1 < k_tiles_q) begin
          sram_b_en  = 1'b1;
          sram_b_buf = src1_buf_q;
          sram_b_row = src1_pf_row_addr[15:0];
        end
      end

      ST_PF_FINISH: begin
        // Prime the src2 (port A) read for the next K-tile's lane 0 so its data
        // is ready when ST_READ_USE resumes (rd_lane_w == lane_q == 0, ktile_q
        // already incremented). Port B is idle here — the final prefetch row
        // issued at lane 15 is latched into scratch this cycle.
        if (int'(rd_lane_w) < SYS_DIM) begin
          if (src2_is_wbuf) begin
            sram_w_en  = 1'b1;
            sram_w_row = src2_stream_row_addr[15:0];
          end else begin
            sram_a_en = 1'b1;
            sram_a_we = 1'b0;
            sram_a_buf = src2_buf_q;
            sram_a_row = src2_stream_row_addr[15:0];
          end
        end
      end

      ST_DRAIN_RD: begin
        // #116: K-split (flags=1) read-modify-write. Issue a synchronous read
        // of the SAME ACCUM row ST_DRAIN_WR will write next cycle (the address
        // is stable across the RD->WR pair: drain_row_addr_q / drain_grp_q only
        // advance at the end of ST_DRAIN_WR). sram_a_rdata is valid one cycle
        // later, in ST_DRAIN_WR. Only reached when flags_accumulate_q.
        sram_a_en = 1'b1;
        sram_a_we = 1'b0;
        sram_a_buf = dst_buf_q;
        sram_a_row = drain_row_addr_q + {14'h0, drain_grp_q};
      end

      ST_DRAIN_WR: begin
        // Pack four neighboring INT32 accumulators into one 128-bit SRAM row.
        sram_a_en = 1'b1;
        sram_a_we = 1'b1;
        sram_a_buf = dst_buf_q;
        sram_a_row = drain_row_addr_q + {14'h0, drain_grp_q};
        // flags=0: pure overwrite (byte-identical to pre-#116; this is the
        // entire frozen GPT-2 124M bundle — 0 flags=1 MATMULs).
        // flags=1: read-modify-write — ADD the PE partial into the ACCUM
        // contents read in the preceding ST_DRAIN_RD cycle (sram_a_rdata).
        // Signed 32-bit add, truncated/wrapped exactly like systolic_pe acc.
        if (flags_accumulate_q) begin
          sram_a_wdata[31:0]   = $signed(acc_at(drain_row_q, {1'b0, drain_grp_q, 2'b00}))
                               + $signed(sram_a_rdata[31:0]);
          sram_a_wdata[63:32]  = $signed(acc_at(drain_row_q, {1'b0, drain_grp_q, 2'b00} + 5'd1))
                               + $signed(sram_a_rdata[63:32]);
          sram_a_wdata[95:64]  = $signed(acc_at(drain_row_q, {1'b0, drain_grp_q, 2'b00} + 5'd2))
                               + $signed(sram_a_rdata[95:64]);
          sram_a_wdata[127:96] = $signed(acc_at(drain_row_q, {1'b0, drain_grp_q, 2'b00} + 5'd3))
                               + $signed(sram_a_rdata[127:96]);
        end else begin
          sram_a_wdata[31:0]   = acc_at(drain_row_q, {1'b0, drain_grp_q, 2'b00});
          sram_a_wdata[63:32]  = acc_at(drain_row_q, {1'b0, drain_grp_q, 2'b00} + 5'd1);
          sram_a_wdata[95:64]  = acc_at(drain_row_q, {1'b0, drain_grp_q, 2'b00} + 5'd2);
          sram_a_wdata[127:96] = acc_at(drain_row_q, {1'b0, drain_grp_q, 2'b00} + 5'd3);
        end
      end

      ST_DST_CLEAR_WR: begin
        // Non-accumulating MATMUL starts from a clean architectural
        // destination span. Clear the full padded ACCUM tile region once
        // before the first compute tile begins.
        sram_a_en = 1'b1;
        sram_a_we = 1'b1;
        sram_a_buf = dst_buf_q;
        sram_a_row = dst_off_q + dst_clear_row_idx_q[15:0];
        sram_a_wdata = 128'h0;
      end

      default: ;
    endcase
  end

endmodule

`endif // SYSTOLIC_CONTROLLER_SV
