// Single-row SFU instructions. All D inputs are FP16, in units of eight
// values per SRAM word. Keep only one word per operand. RMSNorm reads the
// activation twice, so it does not need a scratch row up to D=1024.
`ifndef SFU_DECODER_ROW_SVH
`define SFU_DECODER_ROW_SVH

module sfu_decoder_row
  import taccel_pkg::*;
(
  input  logic clk, rst_n, dispatch,
  input  logic [3:0] op,
  input  logic [9:0] tile_m, tile_n, tile_k,
  input  logic [11:0] m_exact,
  input  logic [1:0] src2_buf, dst_buf,
  input  logic [15:0] src1_off, src2_off, dst_off,
  output logic busy, fault,
  output logic [3:0] fault_code,
  output logic read_en, write_en,
  output logic [1:0] read_buf,
  output logic [15:0] read_addr, write_addr,
  output logic [127:0] write_data,
  input  logic [127:0] read_data,
  input  logic read_fault, write_fault,
  // The parent owns the pipelined softmax and layernorm resources. These
  // wires are selected only while this sequencer owns the SFU slot.
  output logic [31:0] exp_arg, sqrt_arg, dividend, divisor,
  input  logic [31:0] exp_value, sqrt_value, quotient
);
  localparam logic [3:0] RMS = 4'd13, ROPE = 4'd14, SWIGLU = 4'd15;
  localparam logic [31:0] ONE = 32'h3f80_0000;
  typedef enum logic [4:0] {
    IDLE, EPS_REQ, EPS_GET, X_REQ, X_GET, Y_REQ, Y_GET, COS_REQ, COS_GET,
    SIN_REQ, SIN_GET, SAMPLE, MUL1, MUL2, SUMSQ, ROTATE, PACK, WRITE,
    MEAN, ADD_EPS, ROOT, RECIP, SIGMOID, FAILED
  } state_t;
  state_t state;

  // Widen every range end by one bit before addition. RMS gamma is
  // followed by one complete word holding the FP32 epsilon in [31:0].
  logic [16:0] words, x_end, y_end, dst_end;
  logic unsupported, out_of_bounds;
  assign words   = ({7'd0, tile_n} + 17'd1) << 1;
  assign x_end   = {1'b0, src1_off} + words;
  assign y_end   = {1'b0, src2_off} + words + 17'(op == RMS);
  assign dst_end = {1'b0, dst_off}  + words;
  assign unsupported = (tile_m != 0) || (tile_k != 0) || (m_exact != 1) ||
      (tile_n >= 64) || (op < RMS) || (dst_buf != BUF_ABUF) ||
      (src2_buf != ((op == SWIGLU) ? BUF_ABUF : BUF_WBUF)) ||
      (({1'b0, dst_off} < x_end) && ({1'b0, src1_off} < dst_end)) ||
      ((op == SWIGLU) && ({1'b0, dst_off} < y_end) && ({1'b0, src2_off} < dst_end));
  assign out_of_bounds = (x_end > 17'(ABUF_ROWS)) || (dst_end > 17'(ABUF_ROWS)) ||
      (y_end > ((op == SWIGLU) ? 17'(ABUF_ROWS) : 17'(WBUF_ROWS)));

  logic [3:0] op_q;
  logic [15:0] x_base, y_base, dst_base;
  logic [7:0] word_count;
  logic [6:0] idx, half_words, partner, coeff;
  logic [2:0] lane;
  logic [5:0] tick;
  logic reduce_q, last_word, upper;
  logic [127:0] x_word, y_word, cos_word, sin_word;
  assign busy       = state != IDLE && state != FAILED;
  assign fault      = state == FAILED;
  assign last_word  = ({1'b0, idx} + 8'd1 == word_count);
  assign half_words = word_count[7:1];
  assign upper      = idx >= half_words;
  assign partner    = upper ? idx - half_words : idx + half_words;
  assign coeff      = upper ? partner : idx;
  assign write_en   = state == WRITE;
  assign write_addr = dst_base + {9'd0, idx};

  always_comb begin
    read_en = 1'b1;
    read_buf = BUF_WBUF;
    read_addr = y_base + {9'd0, idx};
    case (state)
      EPS_REQ: read_addr = y_base + {8'd0, word_count};
      X_REQ: begin
        read_buf = BUF_ABUF;
        read_addr = x_base + {9'd0, idx};
      end
      Y_REQ: begin
        read_buf = (op_q == RMS) ? BUF_WBUF : BUF_ABUF;
        if (op_q == ROPE) read_addr = x_base + {9'd0, partner};
      end
      COS_REQ: read_addr = y_base + {9'd0, coeff};
      SIN_REQ: read_addr = y_base + {9'd0, coeff} + {9'd0, half_words};
      default: read_en = 1'b0;
    endcase
  end

  // One FP32 multiplier and one adder serve all three walks. Register the
  // inputs of each primitive to avoid cascading multiply, add and rounding.
  logic [31:0] x, y, c, s, x_q, y_q, c_q, s_q;
  logic [31:0] sum_q, eps_q, mean_q, root_q, inv_q, width_fp;
  logic [31:0] product, prod_q, result_q, factor, add_lhs, add_rhs, add_out;
  logic [31:0] exp_q, denom_q, sigmoid_q [0:7];
  logic [15:0] rounded;
  logic [2:0] x_lane, sigmoid_lane;
  assign x_lane = (state == SIGMOID) ? tick[2:0] : lane;
  // Force a three-bit index after subtraction, including ticks 32 and 33.
  // An unsized memory index may otherwise sign-extend an underflow.
  assign sigmoid_lane = tick[2:0] - 3'd2;
  fp16_to_fp32 u_x (.a(x_word[16*x_lane+:16]), .y(x));
  fp16_to_fp32 u_y (.a(y_word[16*lane+:16]),   .y(y));
  fp16_to_fp32 u_c (.a(cos_word[16*lane+:16]), .y(c));
  fp16_to_fp32 u_s (.a(sin_word[16*lane+:16]), .y(s));
  i32_to_fp32 u_width (.a({21'd0, word_count, 3'b0}), .y(width_fp));
  assign exp_arg = x ^ 32'h8000_0000;
  assign dividend = (state == MEAN) ? sum_q : ONE;
  assign divisor = (state == MEAN) ? width_fp : (state == RECIP) ? root_q : denom_q;
  assign factor = (op_q == ROPE) ? c_q : (op_q == SWIGLU) ? sigmoid_q[lane] :
                  reduce_q ? x_q : inv_q;
  fp32_mul u_mul (
    .a((state == MUL2) ? ((op_q == ROPE) ? y_q : prod_q) : x_q),
    .b((state == MUL2) ? ((op_q == ROPE) ? s_q : y_q) : factor),
    .y(product)
  );
  always_comb begin
    case (state)
      SIGMOID: begin add_lhs = ONE;    add_rhs = exp_q; end
      ADD_EPS: begin add_lhs = mean_q; add_rhs = eps_q; end
      ROTATE: begin
        add_lhs = prod_q;
        add_rhs = upper ? result_q : (result_q ^ 32'h8000_0000);
      end
      default: begin add_lhs = sum_q; add_rhs = prod_q; end
    endcase
  end
  fp32_add u_add (.a(add_lhs), .b(add_rhs), .y(add_out));
  fp32_to_fp16 u_round (.a(result_q), .y(rounded));

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= IDLE;
      fault_code <= FAULT_NONE;
    end else if ((read_en && read_fault) || (write_en && write_fault)) begin
      state <= FAILED;
      fault_code <= FAULT_SRAM_OOB;
    end else begin
      case (state)
        IDLE: if (dispatch) begin
          if (unsupported || out_of_bounds) begin
            state <= FAILED;
            fault_code <= unsupported ? FAULT_UNSUPPORTED_OP : FAULT_SRAM_OOB;
          end else begin
            op_q <= op;
            x_base <= src1_off;
            y_base <= src2_off;
            dst_base <= dst_off;
            word_count <= words[7:0];
            reduce_q <= (op == RMS);
            sum_q <= '0;
            lane <= '0;
            idx <= '0;
            state <= (op == RMS) ? EPS_REQ : X_REQ;
          end
        end
        EPS_REQ: state <= EPS_GET;
        EPS_GET: begin
          // Positive finite epsilon. Invalid epsilon cannot modify ABUF.
          if (read_data[31] || (read_data[30:23] == 8'hff) || (read_data[30:0] == 0)) begin
            state <= FAILED;
            fault_code <= FAULT_UNSUPPORTED_OP;
          end else begin
            eps_q <= read_data[31:0];
            state <= X_REQ;
          end
        end
        X_REQ: state <= X_GET;
        X_GET: begin
          x_word <= read_data;
          state <= reduce_q ? SAMPLE : Y_REQ;
        end
        Y_REQ: state <= Y_GET;
        Y_GET: begin
          y_word <= read_data;
          tick <= '0;
          state <= (op_q == ROPE) ? COS_REQ : (op_q == SWIGLU) ? SIGMOID : SAMPLE;
        end
        COS_REQ: state <= COS_GET;
        COS_GET: begin cos_word <= read_data; state <= SIN_REQ; end
        SIN_REQ: state <= SIN_GET;
        SIN_GET: begin sin_word <= read_data; state <= SAMPLE; end
        SIGMOID: begin
          // Eight gates in ticks 0..7. First result after 18 exp stages,
          // one exp register, one add register, and six divide stages.
          exp_q <= exp_value;
          denom_q <= add_out;
          if (tick >= 26) sigmoid_q[sigmoid_lane] <= quotient;
          tick <= tick + 6'd1;
          if (tick == 33) state <= SAMPLE;
        end
        SAMPLE: begin
          x_q <= x;
          y_q <= y;
          c_q <= c;
          s_q <= s;
          state <= MUL1;
        end
        MUL1: begin
          prod_q <= product;
          state <= reduce_q ? SUMSQ : MUL2;
        end
        SUMSQ: begin
          // Deterministic serial FP32 sum, starting at +0.
          sum_q <= add_out;
          lane <= lane + 3'd1;
          if (lane != 7) state <= SAMPLE;
          else if (!last_word) begin idx <= idx + 7'd1; state <= X_REQ; end
          else begin tick <= '0; state <= MEAN; end
        end
        MEAN, ROOT, RECIP: begin
          // Each shared pipeline has latency six. Keep the operands stable
          // until the corresponding quotient or square root is registered.
          tick <= tick + 6'd1;
          if (tick == 6) begin
            tick <= '0;
            if (state == MEAN) begin mean_q <= quotient; state <= ADD_EPS; end
            else if (state == ROOT) begin root_q <= sqrt_value; state <= RECIP; end
            else begin
              inv_q <= quotient;
              reduce_q <= 1'b0;
              idx <= '0;
              state <= X_REQ;
            end
          end
        end
        ADD_EPS: begin sqrt_arg <= add_out; state <= ROOT; end
        MUL2: begin
          result_q <= product;
          state <= (op_q == ROPE) ? ROTATE : PACK;
        end
        ROTATE: begin result_q <= add_out; state <= PACK; end
        PACK: begin
          write_data[16*lane+:16] <= rounded;
          lane <= lane + 3'd1;
          state <= (lane == 7) ? WRITE : SAMPLE;
        end
        WRITE: begin
          idx <= idx + 7'd1;
          state <= last_word ? IDLE : X_REQ;
        end
        FAILED: state <= FAILED;
        default: state <= IDLE;
      endcase
    end
  end
endmodule

`endif // SFU_DECODER_ROW_SVH
