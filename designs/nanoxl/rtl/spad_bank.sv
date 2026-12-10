// spad_bank.sv -- MacroMind drop-in replacement for NanoXL upstream rtl/spad_bank.sv (same module
// name, parameters, ports and behaviour) that puts the bank in sky130 OpenRAM SRAM macros.
//
// Upstream contract (Ashtonantony28/nanoxl-accelerator rtl/spad_bank.sv): DEPTH lines of 128 bits,
// one write port with byte enables + one read port per cycle, registered read (latency 1 + OREG).
// buf_spad samples rdata only in the cycle after the read (d_valid), so the read data needs to be
// valid for that one cycle; it does not have to be held afterwards.
//
// Mapping (MACRO = 1 and DEPTH % 256 == 0): DEPTH/256 row banks of sky130_sram_1rw1r_128x256_8
// (128-bit word, 256 words, byte write mask, 1141.72 x 632.475 um). Port 0 (RW) only writes,
// port 1 (R) only reads; the row bank of a read is registered so the right dout is selected one
// cycle later. MACRO_W = 64 uses two sky130_sram_1rw1r_64x256_8 side by side per row bank instead.
// Anything else falls back to the upstream flop array (same code as upstream g_auto).
//
// Same-line read + write in one cycle: upstream defines read-first, but the OpenRAM macro
// leaves a simultaneous write and read of one address undefined (its model prints a warning).
// NanoXL's schedulers never do it on the tiny-model runs (the simulation model below counts
// collisions and the testbench fails if there is one); see docs/nanoxl-macro-variant.md.
// Simulation mutants (designs/nanoxl/sim/run_sim.py --mutants; never defined for synthesis):
//   NANOXL_MUTANT=1 read row bank not registered, 2 write mask ignored, 3 write row-bank select ignored.
`ifndef NANOXL_MUTANT
`define NANOXL_MUTANT 0
`endif
`ifndef NANOXL_MACRO
`define NANOXL_MACRO 1
`endif
`ifndef NANOXL_MACRO_W
`define NANOXL_MACRO_W 128
`endif
module spad_bank #(
    parameter int DEPTH     = 256,
    parameter int OREG      = 0,
    parameter int RAM_STYLE = 0,
    parameter int MACRO     = `NANOXL_MACRO,
    parameter int MACRO_W   = `NANOXL_MACRO_W
) (
    input  logic                     clk,
    input  logic                     we,
    input  logic [$clog2(DEPTH)-1:0] waddr,
    input  logic [127:0]             wdata,
    input  logic [15:0]              wstrb,
    input  logic                     re,
    input  logic [$clog2(DEPTH)-1:0] raddr,
    output logic [127:0]             rdata
);
    localparam int MD   = 256;                              // macro words
    localparam int USE  = (MACRO != 0) && (DEPTH % MD == 0) && (MACRO_W == 128 || MACRO_W == 64);
    localparam int NRB  = DEPTH / MD;                       // row banks
    localparam int RBW  = (NRB > 1) ? $clog2(NRB) : 1;
    localparam int NCOL = 128 / ((MACRO_W == 64) ? 64 : 128);
    localparam int CW   = 128 / NCOL;                       // bits per macro column

    logic [127:0] rd1;

    if (USE) begin : g_macro
        logic [RBW-1:0] wrb, rrb, rrb_q;
        logic [7:0]     wa, ra;
        logic [15:0]    wm;
        assign wm = (`NANOXL_MUTANT == 2) ? 16'hffff : wstrb;
        logic [127:0]   dout [NRB];
        if (NRB > 1) begin : g_rb
            assign wrb = waddr[$clog2(DEPTH)-1 -: RBW];
            assign rrb = raddr[$clog2(DEPTH)-1 -: RBW];
        end else begin : g_rb1
            assign wrb = '0;
            assign rrb = '0;
        end
        assign wa = waddr[7:0];
        assign ra = raddr[7:0];
        always_ff @(posedge clk) begin
            if (re) rrb_q <= rrb;
        end
        for (genvar r = 0; r < NRB; r++) begin : g_row
            logic csw_n, csr_n;
            assign csw_n = !(we && (wrb == RBW'(r) || `NANOXL_MUTANT == 3));
            assign csr_n = !(re && rrb == RBW'(r));
            for (genvar c = 0; c < NCOL; c++) begin : g_col
                /* verilator lint_off UNUSEDSIGNAL */
                logic [CW-1:0] dout0_nc;
                /* verilator lint_on UNUSEDSIGNAL */
                if (CW == 128) begin : g_m128
                    sky130_sram_1rw1r_128x256_8 u_ram (
                        .clk0(clk), .csb0(csw_n), .web0(1'b0), .wmask0(wm), .addr0(wa),
                        .din0(wdata), .dout0(dout0_nc),
                        .clk1(clk), .csb1(csr_n), .addr1(ra), .dout1(dout[r]));
                end else begin : g_m64
                    sky130_sram_1rw1r_64x256_8 u_ram (
                        .clk0(clk), .csb0(csw_n), .web0(1'b0), .wmask0(wm[c*8 +: 8]), .addr0(wa),
                        .din0(wdata[c*64 +: 64]), .dout0(dout0_nc),
                        .clk1(clk), .csb1(csr_n), .addr1(ra), .dout1(dout[r][c*64 +: 64]));
                end
            end
        end
        assign rd1 = dout[(`NANOXL_MUTANT == 1) ? rrb : rrb_q];
    end else begin : g_flops
        logic [127:0] mem [0:DEPTH-1];
        always_ff @(posedge clk) begin
            if (re) rd1 <= mem[raddr];
        end
        always_ff @(posedge clk) begin
            if (we) begin
                for (int b = 0; b < 16; b++)
                    if (wstrb[b]) mem[waddr][b*8 +: 8] <= wdata[b*8 +: 8];
            end
        end
`ifndef SYNTHESIS
        initial for (int i = 0; i < DEPTH; i++) mem[i] = '0;
`endif
    end

    if (OREG != 0) begin : g_oreg
        logic [127:0] rd2;
        always_ff @(posedge clk) rd2 <= rd1;
        assign rdata = rd2;
    end else begin : g_noreg
        assign rdata = rd1;
    end
endmodule
