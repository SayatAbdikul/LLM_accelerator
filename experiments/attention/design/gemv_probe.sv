// Timing and arithmetic experiment only. No production instruction or bus changes.
// One query, 16/32/64 INT8 elements, key-major weights, one-cycle SRAM reads.
// A two-bit shift encodes 1, 2 or 4 input beats per score.
module gemv_probe (
  input logic clk, reset_n, start,
  input logic [1:0] shift,
  input logic [6:0] strips,
  output logic busy,
  output logic read_en,
  output logic [1:0] query_addr,
  output logic [13:0] key_addr,
  input logic [127:0] query_data, key_data,
  output logic write_en,
  output logic [8:0] write_addr,
  output logic [127:0] write_data
);
  typedef enum logic [2:0] {IDLE, CLEAR, SETUP, REQUEST, FEED, FLUSH, PREP, WRITE} state_t;
  state_t state;
  logic [1:0] shift_q, slot;
  logic [6:0] strip, count, width_beats, beat, issue;
  logic [2:0] remaining;
  logic [4:0] valid;
  logic [3:0] tag [0:4];
  logic signed [15:0] product [0:15];
  logic signed [16:0] sum2 [0:7];
  logic signed [17:0] sum4 [0:3];
  logic signed [18:0] sum8 [0:1];
  logic signed [19:0] sum16;
  logic signed [31:0] result [0:15];

  assign busy = state != IDLE;
  assign width_beats = 7'd16 << shift_q;
  assign issue = state == REQUEST ? 7'd0 : beat + 7'd1;
  assign read_en = state == REQUEST || (state == FEED && issue < width_beats);
  assign query_addr = issue[1:0] & (shift_q == 2 ? 2'b11 : {1'b0,shift_q[0]});
  assign key_addr = ({3'b0,strip,4'b0} << shift_q) + {7'b0,issue};
  assign write_en = state == WRITE;
  assign write_addr = {strip,slot};
  for (genvar lane = 0; lane < 4; lane++) begin : output_lanes
    assign write_data[32*lane +: 32] = result[4*int'(slot)+lane];
  end

  always_ff @(posedge clk) begin
    if (!reset_n) begin
      state <= IDLE;
      valid <= 0;
    end else begin
      case (state)
        IDLE: if (start && shift != 3 && strips != 0) begin
          shift_q <= shift;
          count <= strips;
          strip <= 0;
          state <= CLEAR;
        end
        CLEAR: begin
          for (int i = 0; i < 16; i++) result[i] <= 0;
          valid <= 0;
          state <= SETUP;
        end
        SETUP: begin
          beat <= 0;
          state <= REQUEST;
        end
        REQUEST: state <= FEED;
        FEED, FLUSH: begin
          valid <= {valid[3:0],state == FEED};
          tag[0] <= 4'(beat >> shift_q);
          for (int i = 1; i < 5; i++) tag[i] <= tag[i-1];
          if (state == FEED) begin
            for (int i = 0; i < 16; i++)
              product[i] <= $signed(query_data[8*i +: 8]) * $signed(key_data[8*i +: 8]);
            if (issue == width_beats) begin
              state <= FLUSH;
              remaining <= 5;
            end else beat <= issue;
          end else if (remaining == 1) state <= PREP;
          else remaining <= remaining - 1;
          for (int i = 0; i < 8; i++) sum2[i] <= product[2*i] + product[2*i+1];
          for (int i = 0; i < 4; i++) sum4[i] <= sum2[2*i] + sum2[2*i+1];
          for (int i = 0; i < 2; i++) sum8[i] <= sum4[2*i] + sum4[2*i+1];
          sum16 <= sum8[0] + sum8[1];
          if (valid[4])
            result[tag[4]] <= result[tag[4]] + {{12{sum16[19]}},sum16};
        end
        PREP: begin
          slot <= 0;
          state <= WRITE;
        end
        WRITE: begin
          if (slot != 3) slot <= slot + 1;
          else if (strip + 1 == count) state <= IDLE;
          else begin
            strip <= strip + 1;
            state <= CLEAR;
          end
        end
        default: state <= IDLE;
      endcase
    end
  end
endmodule
