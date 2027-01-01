// MATMUL.S: a single ABUF activation row times a row-major DRAM weight
// tile. One accepted 128-bit read supplies 16 adjacent output channels.
// There is no ready queue: the pipeline accepts any pattern of DMA beats.
`ifndef STREAM_GEMV_SVH
`define STREAM_GEMV_SVH
module stream_gemv (
  input  logic         clk, rst_n, dispatch, dma_fault,
  input  logic [5:0]   tile_n,
  input  logic [15:0]  beats, act_base, dst_base,
  input  logic         weight_valid,
  input  logic [127:0] weight_data,
  output logic         busy, act_read,
  output logic [15:0]  act_row,
  input  logic [127:0] act_data,
  output logic         write_en,
  output logic [15:0]  dst_row,
  output logic [127:0] dst_data,
  output logic [2:0]   phase
);
  typedef enum logic [2:0] {IDLE, FEED, FLUSH, PRIME, DRAIN} state_t;
  state_t state;
  logic [15:0] left_q;
  logic [5:0] col_q, last_col_q;
  logic [3:0] lane_q;
  logic [1:0] part_q;
  logic first_q, take;
  assign busy = state != IDLE;
  assign take = (state == FEED) && weight_valid;
  // Request an activation word on its first use. The synchronous response
  // aligns with the first weight beat. Keep it for the next 15 K rows.
  assign act_read = take && (col_q == 0) && (lane_q == 0);
  assign write_en = state == DRAIN;
  always_comb begin
    case (state)
      IDLE:  phase = 0;
      FEED:  phase = take ? 3'd2 : 3'd1;
      FLUSH: phase = 4;
      default: phase = 5;
    endcase
  end

  logic v1, v2, first1, first2, new_act1, forward2;
  logic [5:0] col1, col2;
  logic [3:0] lane1;
  logic [127:0] weights1, held_act, act_word;
  logic signed [15:0] products [0:15];
  // Sixteen banks of 64 signed partial sums. The first K row overwrites
  // every entry, so neither reset nor a separate SRAM clear is required.
  logic [511:0] sums [0:63];
  logic [511:0] partial, forwarded, result;
  assign act_word = new_act1 ? act_data : held_act;
  assign dst_data = partial[128*part_q +: 128];
  for (genvar i = 0; i < 16; i++) begin : g_lanes
    logic [31:0] addend;
    assign addend = first2 ? 32'd0 : forward2 ? forwarded[32*i +: 32] : partial[32*i +: 32];
    assign result[32*i +: 32] = addend + {{16{products[i][15]}}, products[i]};
  end

  always_ff @(posedge clk) begin
    if (take) begin
      weights1 <= weight_data;
      new_act1 <= act_read;
      lane1 <= lane_q;
      col1 <= col_q;
      first1 <= first_q;
    end
    if (v1) begin
      if (new_act1) held_act <= act_data;
      for (int i = 0; i < 16; i++)
        products[i] <= $signed(act_word[8*lane1 +: 8]) * $signed(weights1[8*i +: 8]);
      first2 <= first1;
      col2 <= col1;
      // With N=16, consecutive beats update the same word. Bypass a
      // simultaneous read/write regardless of the RAM collision mode.
      forward2 <= v2 && (col1 == col2);
    end
    if (v2) begin
      sums[col2] <= result;
      forwarded <= result;
    end
    if (v1) partial <= sums[col1];
    else if (state == PRIME) partial <= sums[0];
    else if (write_en && part_q == 3 && col_q != last_col_q)
      partial <= sums[col_q + 6'd1];
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= IDLE;
      v1 <= 0;
      v2 <= 0;
    end else if (dma_fault) begin
      state <= IDLE;
      v1 <= 0;
      v2 <= 0;
    end else begin
      v1 <= take;
      v2 <= v1;
      case (state)
        IDLE: if (dispatch) begin
          state <= FEED;
          last_col_q <= tile_n;
          left_q <= beats;
          act_row <= act_base;
          dst_row <= dst_base;
          col_q <= 0;
          lane_q <= 0;
          first_q <= 1;
        end
        FEED: if (take) begin
          left_q <= left_q - 1'b1;
          if (left_q == 1) state <= FLUSH;
          if (act_read) act_row <= act_row + 1'b1;
          if (col_q == last_col_q) begin
            col_q <= 0;
            lane_q <= lane_q + 1'b1;
            first_q <= 0;
          end else col_q <= col_q + 1'b1;
        end
        FLUSH: if (!v1 && v2) state <= PRIME;
        PRIME: begin
          part_q <= 0;
          state <= DRAIN;
        end
        DRAIN: begin
          dst_row <= dst_row + 1'b1;
          part_q <= part_q + 1'b1;
          if (part_q == 3) begin
            if (col_q == last_col_q) state <= IDLE;
            else col_q <= col_q + 1'b1;
          end
        end
        default: state <= IDLE;
      endcase
    end
  end
endmodule
`endif
