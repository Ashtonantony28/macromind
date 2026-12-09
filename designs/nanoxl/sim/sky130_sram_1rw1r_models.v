// Quiet behavioural models of the OpenRAM sky130 1rw1r macros used by designs/nanoxl, for simulation
// only (synthesis uses the ORFS .lib/.lef black boxes). Timing follows the OpenRAM model in
// platforms/sky130ram: inputs are latched at the rising edge, dout goes X right after the edge
// and the read data arrives after the falling edge, so a design that sampled dout too early, or in
// any cycle but the one after the read, gets X. The write happens at the falling edge.
// Differences from the OpenRAM model: no $display per access, dout changes through non-blocking
// assignments (no race with the flops that sample it at the same edge), memory starts at zero
// like upstream spad_bank (define SRAM_INIT_X to start at X instead), and a simultaneous write and
// read of one address -- undefined in the real macro -- is a $fatal error (define SRAM_COLLISION_OK to only
// count it in `collisions` and return X).
module sram_1rw1r_model #(parameter W = 128, parameter NM = 16) (
    input           clk0, csb0, web0,
    input  [NM-1:0] wmask0,
    input  [7:0]    addr0,
    input  [W-1:0]  din0,
    output reg [W-1:0] dout0,
    input           clk1, csb1,
    input  [7:0]    addr1,
    output reg [W-1:0] dout1
);
    reg [W-1:0] mem [0:255];
    reg         csb0_r, web0_r, csb1_r, coll_r;
    reg [NM-1:0] wmask0_r;
    reg [7:0]   addr0_r, addr1_r;
    reg [W-1:0] din0_r;
    integer     collisions;
    integer     i;
    initial begin
        collisions = 0;
        for (i = 0; i < 256; i = i + 1)
`ifdef SRAM_INIT_X
            mem[i] = {W{1'bx}};
`else
            mem[i] = {W{1'b0}};
`endif
    end
    always @(posedge clk0) begin
        csb0_r   <= csb0;
        web0_r   <= web0;
        wmask0_r <= wmask0;
        addr0_r  <= addr0;
        din0_r   <= din0;
        if (!csb0) dout0 <= {W{1'bx}};
    end
    always @(posedge clk1) begin
        csb1_r  <= csb1;
        addr1_r <= addr1;
        coll_r  <= !csb0 && !web0 && !csb1 && addr0 == addr1;
        if (!csb0 && !web0 && !csb1 && addr0 == addr1) begin
            collisions = collisions + 1;
`ifndef SRAM_COLLISION_OK
            $fatal(1, "%m: simultaneous write and read of address %0d (undefined in the OpenRAM macro)", addr0);
`endif
        end
        if (!csb1) dout1 <= {W{1'bx}};
    end
    always @(negedge clk0) begin : wr
        integer b;
        if (!csb0_r && !web0_r)
            for (b = 0; b < NM; b = b + 1)
                if (wmask0_r[b]) mem[addr0_r][b*8 +: 8] <= din0_r[b*8 +: 8];
        if (!csb0_r && web0_r) dout0 <= mem[addr0_r];
    end
    always @(negedge clk1) begin
        if (!csb1_r) dout1 <= coll_r ? {W{1'bx}} : mem[addr1_r];
    end
endmodule

module sky130_sram_1rw1r_128x256_8 (
    input clk0, input csb0, input web0, input [15:0] wmask0, input [7:0] addr0, input [127:0] din0,
    output [127:0] dout0, input clk1, input csb1, input [7:0] addr1, output [127:0] dout1);
    sram_1rw1r_model #(.W(128), .NM(16)) m (.clk0(clk0), .csb0(csb0), .web0(web0), .wmask0(wmask0),
        .addr0(addr0), .din0(din0), .dout0(dout0), .clk1(clk1), .csb1(csb1), .addr1(addr1), .dout1(dout1));
endmodule

module sky130_sram_1rw1r_64x256_8 (
    input clk0, input csb0, input web0, input [7:0] wmask0, input [7:0] addr0, input [63:0] din0,
    output [63:0] dout0, input clk1, input csb1, input [7:0] addr1, output [63:0] dout1);
    sram_1rw1r_model #(.W(64), .NM(8)) m (.clk0(clk0), .csb0(csb0), .web0(web0), .wmask0(wmask0),
        .addr0(addr0), .din0(din0), .dout0(dout0), .clk1(clk1), .csb1(csb1), .addr1(addr1), .dout1(dout1));
endmodule
