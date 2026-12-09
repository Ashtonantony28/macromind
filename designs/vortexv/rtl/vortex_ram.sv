// MacroMind: drop-in replacement for Vortex-V's rtl/fpga/vortex_ram.sv (same module
// name, parameters and ports) that puts the SoC's unified RAM into sky130 OpenRAM
// macros, sky130_sram_1rw1r_64x256_8 (64-bit word, 256 deep, byte write mask; port 0
// read/write, port 1 read only).
//
// Mapping (SYNC=1 only; that is Vortex-V's block-RAM interface, ADR 0012):
//   The RAM is kept twice, as two mirrored banks of BYTES/2048 macros each:
//     fetch bank  port 1 reads the 64-bit word holding iaddr0, every cycle
//     data bank   port 1 reads the word holding daddr, in every cycle without a store
//   Every store writes the same bytes into both banks on port 0, so the banks never
//   differ. 16 KiB -> 8 macros per bank, 16 macros.
//
// Behaviour against upstream's SYNC=1 model:
//   * idata0 and drdata: identical, a cycle after the address.
//   * idata1: only valid when iaddr1 is in the same 64-bit word as iaddr0 (the
//     macro gives one word per port). The out-of-order core at WIDTH=1 never uses
//     it (its second decoder's outputs are dead), so the hardened build is WIDTH=1.
//     Elsewhere idata1 reads 0.
//   * Self-modifying code, same cycle: upstream returns the OLD word when a fetch
//     and a store hit the same word in one cycle. The macro's read-during-write on
//     two ports is undefined, so that case is not supported. RISC-V needs a
//     FENCE.I between a store and executing it anyway, and the simulation model
//     counts such collisions (sim_fetch_collisions) so the tests can show none happen.
//   * drdata in the cycle after a store: upstream returns the old word at daddr;
//     here the data port does not read during a store and drdata holds the last
//     read. The core never consumes load data in that cycle (one data port: a
//     store cycle carries no load).
//
// SYNC=0, or a size that is not a multiple of 2 KiB, falls back to the upstream
// behavioural model unchanged (FORCE_FLOPS=1 forces it).
//
// Simulation (define MACROMIND_SIM): INIT_FILE is loaded straight into both banks'
// macro models, which must expose `mem` (designs/spikemesh/sim model does).
`ifndef VORTEX_RAM_SV
`define VORTEX_RAM_SV
module vortex_ram #(
  parameter int unsigned XLEN       = 64,
  parameter int unsigned BYTES      = 16384,          // power of 2
  parameter logic [XLEN-1:0] BASE   = 64'h8000_0000,
  parameter              INIT_FILE  = "",  // untyped: Icarus overrides it with -P
  parameter bit          SYNC       = 1'b0,
  parameter int unsigned FORCE_FLOPS = 0
) (
  input  logic             clk,

  input  logic [XLEN-1:0]  iaddr0,
  output logic [31:0]      idata0,
  input  logic [XLEN-1:0]  iaddr1,
  output logic [31:0]      idata1,

  input  logic [XLEN-1:0]  daddr,
  output logic [XLEN-1:0]  drdata,     // the addressed bytes in the low bits
  input  logic             dwe,
  input  logic [1:0]       dsize,      // 0=byte .. 3=doubleword
  input  logic [XLEN-1:0]  dwdata
);
  localparam int unsigned NB    = XLEN / 8;             // bytes per word
  localparam int unsigned OW    = $clog2(NB);           // byte offset bits
  localparam int unsigned WORDS = BYTES / NB;
  localparam int unsigned IW    = $clog2(WORDS);        // word index bits

  localparam int unsigned M_DEPTH = 256;                // sky130_sram_1rw1r_64x256_8
  localparam int unsigned M_WIDTH = 64;
  localparam int unsigned M_AW    = 8;
  localparam bit USE_MACRO = (FORCE_FLOPS == 0) && SYNC && (XLEN == M_WIDTH)
                             && (WORDS % M_DEPTH == 0) && (WORDS >= M_DEPTH);
  localparam int unsigned NBANK = USE_MACRO ? WORDS / M_DEPTH : 1;   // macros per mirror
  localparam int unsigned BW    = (NBANK > 1) ? $clog2(NBANK) : 1;

  // Word index of an address inside the RAM window
  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic [IW-1:0] widx(input logic [XLEN-1:0] a);
    logic [XLEN-1:0] off;
    off  = a - BASE;
    widx = off[OW +: IW];
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  // Byte enables and shifted write data, as upstream
  logic [OW-1:0]   dofs;
  logic [NB-1:0]   be;
  logic [XLEN-1:0] wshift;
  assign dofs   = daddr[OW-1:0];
  assign be     = NB'(((1 << (1 << dsize)) - 1) << dofs);
  assign wshift = dwdata << {dofs, 3'b000};

  if (!USE_MACRO) begin : g_flops
    // ---- upstream rtl/fpga/vortex_ram.sv, unchanged ----
    logic [XLEN-1:0] mem [WORDS];
    initial begin
      for (int i = 0; i < WORDS; i++) mem[i] = '0;
      if (INIT_FILE != "") $readmemh(INIT_FILE, mem);
    end
    logic [XLEN-1:0] iw0, iw1;
    logic [31:0]     i0_c, i1_c;
    logic [XLEN-1:0] d_c;
    assign iw0  = mem[widx(iaddr0)];
    assign iw1  = mem[widx(iaddr1)];
    assign i0_c = iaddr0[2] ? iw0[63:32] : iw0[31:0];
    assign i1_c = iaddr1[2] ? iw1[63:32] : iw1[31:0];
    assign d_c  = mem[widx(daddr)] >> {dofs, 3'b000};
    if (SYNC) begin : g_sync
      always_ff @(posedge clk) begin
        idata0 <= i0_c;
        idata1 <= i1_c;
        drdata <= d_c;
      end
    end else begin : g_comb
      assign idata0 = i0_c;
      assign idata1 = i1_c;
      assign drdata = d_c;
    end
    always_ff @(posedge clk) begin
      if (dwe) begin
        for (int b = 0; b < NB; b++)
          if (be[b]) mem[widx(daddr)][b*8 +: 8] <= wshift[b*8 +: 8];
      end
    end
  end else begin : g_macro
    logic [IW-1:0] fw, dw;                 // word index: fetch, data
    logic [BW-1:0] fbank, dbank;
    assign fw    = widx(iaddr0);
    assign dw    = widx(daddr);
    assign fbank = (NBANK > 1) ? BW'(fw >> M_AW) : '0;
    assign dbank = (NBANK > 1) ? BW'(dw >> M_AW) : '0;

    logic [M_WIDTH-1:0] fdout [NBANK];
    logic [M_WIDTH-1:0] ddout [NBANK];

    for (genvar b = 0; b < NBANK; b++) begin : g_bank
      logic wsel;
      assign wsel = dwe && (dbank == BW'(b));
      // fetch mirror: port 0 = stores, port 1 = instruction fetch (always reading)
      sky130_sram_1rw1r_64x256_8 u_fetch (
        .clk0   (clk),
        .csb0   (!wsel),
        .web0   (1'b0),
        .wmask0 (be),
        .addr0  (dw[M_AW-1:0]),
        .din0   (wshift),
        .dout0  (),
        .clk1   (clk),
        .csb1   (!(fbank == BW'(b))),
        .addr1  (fw[M_AW-1:0]),
        .dout1  (fdout[b])
      );
      // data mirror: port 0 = stores, port 1 = loads (idle during a store)
      sky130_sram_1rw1r_64x256_8 u_data (
        .clk0   (clk),
        .csb0   (!wsel),
        .web0   (1'b0),
        .wmask0 (be),
        .addr0  (dw[M_AW-1:0]),
        .din0   (wshift),
        .dout0  (),
        .clk1   (clk),
        .csb1   (!(!dwe && (dbank == BW'(b)))),
        .addr1  (dw[M_AW-1:0]),
        .dout1  (ddout[b])
      );
`ifdef MACROMIND_SIM
      // Load the program image into both mirrors (simulation only)
      initial begin : init_bank
        logic [XLEN-1:0] img [WORDS];
        for (int i = 0; i < WORDS; i++) img[i] = '0;
        if (INIT_FILE != "") $readmemh(INIT_FILE, img);
        for (int i = 0; i < M_DEPTH; i++) begin
          u_fetch.mem[i] = img[b*M_DEPTH + i];
          u_data.mem[i]  = img[b*M_DEPTH + i];
        end
      end
`endif
    end

    // Read data: registered bank selects and offsets pick the macro output.
    logic [BW-1:0]   fbank_q, dbank_q;
    logic            fhi_q, drd_q;
    logic [OW-1:0]   dofs_q;
    logic [XLEN-1:0] dhold;
    logic [XLEN-1:0] fword, dword;
    always_ff @(posedge clk) begin
      fbank_q <= fbank;
      fhi_q   <= iaddr0[2];
      drd_q   <= !dwe;
      if (!dwe) begin
        dbank_q <= dbank;
        dofs_q  <= dofs;
      end
      dhold   <= drdata;
    end
    assign fword  = fdout[fbank_q];
    assign dword  = ddout[dbank_q];
    assign idata0 = fhi_q ? fword[63:32] : fword[31:0];
    assign drdata = drd_q ? (dword >> {dofs_q, 3'b000}) : dhold;

    // idata1: the other half of the fetched word when pc+4 is in it (see header)
    logic same_q;
    always_ff @(posedge clk) same_q <= (widx(iaddr1) == fw) && !iaddr0[2];
    assign idata1 = same_q ? fword[63:32] : 32'h0;

`ifdef MACROMIND_SIM
    // Count same-cycle fetch/store hits on one word (unsupported, see header).
    int unsigned sim_fetch_collisions = 0;
    always @(posedge clk)
      if (dwe && (fw == dw)) sim_fetch_collisions <= sim_fetch_collisions + 1;
`endif
  end
endmodule : vortex_ram
`endif
