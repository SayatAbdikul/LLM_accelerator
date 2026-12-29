// Synthetic read ports and an independently generated INT32 scoreboard.
module gemv_tb;
  logic clk = 0, reset_n = 0, start = 0;
  logic [1:0] shift, query_addr;
  logic [6:0] strips;
  logic [13:0] key_addr;
  logic [8:0] write_addr;
  logic busy, read_en, write_en;
  logic [127:0] query_data, key_data, write_data;
  logic [127:0] q [0:3], k [0:4095], expected [0:255];
  int config_fd, reads, writes, clocks, trials, d, n, rc;
  gemv_probe dut (.*);
  always #1 clk = ~clk;
  always @(posedge clk) begin
    if (read_en) begin
      if (key_addr !== reads[13:0] || query_addr != (reads % (d/16)))
        $fatal(1,"bad read address");
      query_data <= q[query_addr];
      key_data <= k[key_addr];
      reads = reads + 1;
    end
    if (write_en) begin
      if (read_en || write_addr !== writes[8:0] || write_data !== expected[writes])
        $fatal(1,"bad score at %0d got %h expected %h",writes,write_data,expected[writes]);
      writes = writes + 1;
    end
  end
  initial begin
    repeat(2) @(negedge clk);
    reset_n = 1;
    trials = 0;
    config_fd = $fopen("cases.txt","r");
    if (!config_fd) $fatal(1,"no input");
    while ($fscanf(config_fd,"%d %d",d,n) == 2) begin
      reads = 0;
      writes = 0;
      clocks = 0;
      for (int j = 0; j < d/16; j++) begin
        rc = $fscanf(config_fd,"%h",q[j]);
        if (rc != 1) $fatal(1,"query");
      end
      for (int j = 0; j < d*n/16; j++) begin
        rc = $fscanf(config_fd,"%h",k[j]);
        if (rc != 1) $fatal(1,"key");
      end
      for (int j = 0; j < n/4; j++) begin
        rc = $fscanf(config_fd,"%h",expected[j]);
        if (rc != 1) $fatal(1,"reference");
      end
      shift = (d==16) ? 0 : (d==32) ? 1 : 2;
      strips = n/16;
      start = 1;
      @(negedge clk);
      start = 0;
      // Dispatch operands must be latched.
      shift = 3;
      strips = 0;
      if (!busy) $fatal(1,"dispatch missed");
      while (busy) begin
        clocks++;
        if (clocks>10000) $fatal(1,"timeout");
        @(negedge clk);
      end
      if (reads != n*d/16 || writes != n/4) $fatal(1,"incorrect traffic");
      $display("MEASURE %0d %0d %0d %0d %0d",d,n,clocks,reads,writes);
      trials++;
    end
    if (trials==0) $fatal(1,"empty campaign");
    $fclose(config_fd);
    $finish;
  end
endmodule
