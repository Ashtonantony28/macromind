# Per-configuration knobs for designs/vortexv/config.mk.
# Every config: vortex_soc with SYNC_MEM=1 (ADR 0012), the out-of-order core at WIDTH=1,
# and the 16 KiB RAM as two mirrored banks of 8 x sky130_sram_1rw1r_64x256_8
# (1040.76 x 403.035 um each) = 16 macros. See docs/vortexv-macro-variant.md.
ifeq ($(VV_CONFIG),w1)
  # the hardened configuration: branch speculation, LSQ, pipelined Xmlacc (run_sim.py "w1")
  VV_DEFINES := -D VV_WIDTH=1 -D VV_SPEC=1 -D VV_LSQ=1 -D VV_XM_LATENCY=3 -D VV_CAPCMP=0
else ifeq ($(VV_CONFIG),w1_min)
  # the plain out-of-order core (run_sim.py "w1_min")
  VV_DEFINES := -D VV_WIDTH=1 -D VV_SPEC=0 -D VV_LSQ=0 -D VV_XM_LATENCY=1 -D VV_CAPCMP=0
else
  $(error unknown VV_CONFIG=$(VV_CONFIG))
endif
VV_DIE ?= 0 0 4500 4500
VV_CORE ?= 10 10 4490 4490
VV_CLOCK ?= 50.0
