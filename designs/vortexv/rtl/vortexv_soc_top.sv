// MacroMind: hardened top for Vortex-V. Wraps upstream rtl/soc/vortex_soc with the
// core configuration from defines (configs.mk), so the ORFS flow needs no parameter
// overrides. The SoC RAM is designs/vortexv/rtl/vortex_ram.sv (16 OpenRAM macros).
`default_nettype none
`ifndef VV_WIDTH
  `define VV_WIDTH 1
`endif
`ifndef VV_SPEC
  `define VV_SPEC 1
`endif
`ifndef VV_LSQ
  `define VV_LSQ 1
`endif
`ifndef VV_XM_LATENCY
  `define VV_XM_LATENCY 3
`endif
`ifndef VV_CAPCMP
  `define VV_CAPCMP 0
`endif
module vortexv_soc_top (
  input  wire       clk,
  input  wire       rst_n,
  output wire       uart_tx,
  output wire [3:0] leds,
  input  wire [1:0] cap_in,
  output wire [7:0] cmp_out,
  output wire       done,
  output wire       pass
);
  vortex_soc #(
    .CORE_OOO      (1'b1),
    .WIDTH         (`VV_WIDTH),
    .SPEC_BRANCHES (`VV_SPEC),
    .LSQ           (`VV_LSQ),
    .XM_LATENCY    (`VV_XM_LATENCY),
    .SYNC_MEM      (1),
    .XM_PORTS      (1),
    .CAPCMP        (`VV_CAPCMP)
  ) u_soc (
    .clk     (clk),
    .rst_n   (rst_n),
    .uart_tx (uart_tx),
    .leds    (leds),
    .cap_in  (cap_in),
    .cmp_out (cmp_out),
    .done    (done),
    .pass    (pass)
  );
endmodule
`default_nettype wire
