# MacroMind: NanoXL transformer accelerator (nanoxl_top) on sky130hd, scratchpad / weight / KV buffers in
# OpenRAM sky130_sram_1rw1r_128x256_8 macros (designs/nanoxl/rtl/spad_bank.sv).
# Usage: make -C $FLOW_HOME DESIGN_CONFIG=$PWD/designs/nanoxl/config.mk NX_CONFIG=asic40 [target]
NX_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
NX_CONFIG ?= asic40
include $(NX_DIR)/configs.mk

export DESIGN_NICKNAME = nanoxl_$(NX_CONFIG)
export DESIGN_NAME     = nanoxl_top
export PLATFORM        = sky130hd

export SYNTH_HDL_FRONTEND = slang
export VERILOG_FILES   = $(addprefix $(NX_DIR)/,$(shell cat $(NX_DIR)/files.f))
# read_slang elaborates the top itself, so top parameters are slang -G overrides (ORFS's
# VERILOG_TOP_PARAMS chparam runs after elaboration and would not reach the buffers)
export VERILOG_DEFINES = $(addprefix -G ,$(NX_PARAMS))
export SDC_FILE        = $(NX_DIR)/constraint.sdc
export NX_CLOCK_PERIOD ?= $(NX_CLOCK)

NX_RAM := sky130_sram_1rw1r_128x256_8
NX_RAM_DIR := $(FLOW_HOME)/platforms/sky130ram/$(NX_RAM)
# Re-fractured LEF (same pins, same OBS area per layer, 1.78 M -> 0.26 M OBS rectangles): the original
# made pdngen need > 14 GB with 40 instances (7.3 GB with this one). Generated on first use, gitignored.
NX_LEF := $(NX_DIR)/lef/$(NX_RAM)_abstract.lef
$(shell test -s $(NX_LEF) || python3 -I $(NX_DIR)/../../scripts/make_abstract_lef.py $(NX_RAM_DIR)/$(NX_RAM).lef $(NX_LEF) --check)
export ADDITIONAL_LEFS = $(NX_LEF)
export ADDITIONAL_LIBS = $(NX_RAM_DIR)/$(NX_RAM)_TT_1p8V_25C.lib
export ADDITIONAL_GDS  = $(NX_RAM_DIR)/$(NX_RAM).gds

export DIE_AREA  = $(NX_DIE)
export CORE_AREA = $(NX_CORE)
export MACRO_PLACE_HALO ?= 40 40
export PLACE_DENSITY ?= 0.45
export TNS_END_PERCENT ?= 100
export SKIP_LAST_GASP ?= 1
# Every placer gets the same flow. Routability-driven global placement is off: this design's local
# RUDY congestion never drops below ~1.7-1.85 (7.8 and 9.2 mm dies alike), so routability mode spent
# hours inflating and then reverted anyway. Timing-driven mode stays on: with it off, the post-placement
# repair_design piled fanout buffers into one spot and detailed placement failed (DPL-0036, 317 cells).
# GRT keeps going on overflow so each placer reports its overflow instead of failing.
export GPL_ROUTABILITY_DRIVEN ?= 0
export GLOBAL_ROUTE_ARGS ?= -congestion_iterations 30 -congestion_report_iter_step 5 -verbose -allow_congestion
# small memories left in flops (largest: the array accumulator, 64 x 256 bits; DMA load FIFOs 128 x 128)
export SYNTH_MEMORY_MAX_BITS ?= 32768
export PDN_TCL = $(NX_DIR)/pdn.tcl
export POST_PDN_TCL = $(NX_DIR)/post_pdn.tcl
