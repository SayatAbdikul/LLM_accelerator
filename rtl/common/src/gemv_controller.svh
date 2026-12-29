// Single-query MATMUL. The control unit checks the tile shape, operand
// placements and full address ranges before dispatch. Each 16-key strip
// costs 3 startup + D feed + 5 flush + 5 drain clocks, D = 16, 32 or 64.
// The three addresses are in 16-byte units. Both input reads are synchronous.
`ifndef GEMV_CONTROLLER_SVH
`define GEMV_CONTROLLER_SVH

module gemv_controller (
  input  logic         clk,
  input  logic         rst_n,
  input  logic         dispatch,
  input  logic [5:0]   tile_n,       // last 16-key strip
  input  logic [1:0]   tile_k,       // last 16-byte beat per key (0, 1 or 3)
  input  logic [15:0]  query_base,
  input  logic [15:0]  key_base,
  input  logic [15:0]  score_base,
  output logic         busy,
  output logic         read_en,
  output logic [15:0]  query_row,
  output logic [15:0]  key_row,
  input  logic [127:0] query_data,
  input  logic [127:0] key_data,
  output logic         write_en,
  output logic [15:0]  score_row,
  output logic [127:0] score_data,
  output logic [2:0]   obs_phase
);
  typedef enum logic [2:0] {IDLE, CLEAR, SETUP, REQUEST, FEED, FLUSH, PREP, WRITE} state_t;
  state_t state;
  logic [15:0] query_base_q;
  logic [5:0] strips_left_q;
  logic [1:0] last_chunk_q, slot_q;
  logic [5:0] beat_q;
  logic [1:0] issue_chunk;
  logic [2:0] flush_left_q;
  logic [4:0] valid_q;
  logic [3:0] tag_q [0:4];
  logic signed [15:0] product [0:15];
  logic signed [16:0] sum2 [0:7];
  logic signed [17:0] sum4 [0:3];
  logic signed [18:0] sum8 [0:1];
  logic signed [19:0] sum16;
  logic signed [31:0] scores [0:15];

  // REQUEST primes the first read. During FEED consume beat_q while
  // simultaneously issuing the next read unless this is the final beat.
  logic last_beat;
  assign busy = state != IDLE;
  assign last_beat = beat_q == {last_chunk_q, 4'hf};
  assign issue_chunk = (state == REQUEST) ? 2'd0 : beat_q[1:0] + 2'd1;
  assign read_en = (state == REQUEST) || ((state == FEED) && !last_beat);
  assign query_row = query_base_q + {14'd0, (issue_chunk & last_chunk_q)};
  assign write_en = (state == WRITE);
  for (genvar lane = 0; lane < 4; lane++) begin : g_score
    assign score_data[32*lane +: 32] = scores[{slot_q, 2'(lane)}];
  end

  always_comb begin
    case (state)
      IDLE:    obs_phase = 3'd0;
      FEED:    obs_phase = 3'd2;
      FLUSH:   obs_phase = 3'd4;
      PREP,
      WRITE:   obs_phase = 3'd5;
      default: obs_phase = 3'd1; // clear, setup and prime
    endcase
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= IDLE;
      valid_q <= '0;
    end else begin
      case (state)
        IDLE: if (dispatch) begin
          // A subsequent CONFIG_TILE may retire while this operation runs.
          last_chunk_q <= tile_k;
          strips_left_q <= tile_n;
          query_base_q <= query_base;
          key_row <= key_base;
          score_row <= score_base;
          state <= CLEAR;
        end
        CLEAR: begin
          valid_q <= '0;
          state <= SETUP;
        end
        SETUP: begin
          beat_q <= '0;
          state <= REQUEST;
        end
        REQUEST: state <= FEED;
        FEED, FLUSH: begin
          valid_q <= {valid_q[3:0], (state == FEED)};
          if (state == FEED) begin
            if (last_beat) begin
              state <= FLUSH;
              flush_left_q <= 3'd5;
            end else beat_q <= beat_q + 6'd1;
          end else if (flush_left_q == 1) state <= PREP;
          else flush_left_q <= flush_left_q - 3'd1;
        end
        PREP: begin
          slot_q <= '0;
          state <= WRITE;
        end
        WRITE: begin
          score_row <= score_row + 16'd1;
          if (slot_q != 3) slot_q <= slot_q + 2'd1;
          else if (strips_left_q == 0) state <= IDLE;
          else begin
            strips_left_q <= strips_left_q - 6'd1;
            state <= CLEAR;
          end
        end
        default: state <= IDLE;
      endcase
      if (read_en) key_row <= key_row + 16'd1;
    end
  end

  // Register each level of the signed reduction. A five-stage tag pipeline
  // carries the score index. Consecutive chunks of a key use the same
  // accumulator. Only the local 16 scores are cleared, never an SRAM tile.
  always_ff @(posedge clk) begin
    if (state == CLEAR) begin
      for (int i = 0; i < 16; i++) scores[i] <= '0;
    end else if (state == FEED || state == FLUSH) begin
      if (state == FEED) begin
        case (last_chunk_q)
          2'd0:    tag_q[0] <= beat_q[3:0];
          2'd1:    tag_q[0] <= beat_q[4:1];
          default: tag_q[0] <= beat_q[5:2];
        endcase
        for (int i = 0; i < 16; i++)
          product[i] <= $signed(query_data[8*i +: 8]) * $signed(key_data[8*i +: 8]);
      end
      for (int i = 1; i < 5; i++) tag_q[i] <= tag_q[i-1];
      for (int i = 0; i < 8; i++) sum2[i] <= product[2*i] + product[2*i+1];
      for (int i = 0; i < 4; i++) sum4[i] <= sum2[2*i] + sum2[2*i+1];
      for (int i = 0; i < 2; i++) sum8[i] <= sum4[2*i] + sum4[2*i+1];
      sum16 <= sum8[0] + sum8[1];
      if (valid_q[4])
        scores[tag_q[4]] <= scores[tag_q[4]] + {{12{sum16[19]}}, sum16};
    end
  end
endmodule

`endif // GEMV_CONTROLLER_SVH
