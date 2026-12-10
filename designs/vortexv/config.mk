# MacroMind: Vortex-V SoC (out-of-order RV64 core + Xmlacc) on sky130hd, with its RAM in
# 16 OpenRAM sky130_sram_1rw1r_64x256_8 macros.
# Usage: make -C $FLOW_HOME DESIGN_CONFIG=$PWD/designs/vortexv/config.mk VV_CONFIG=w1 [target]
# VV_CONFIG: w1 (hardened default), w1_min. See configs.mk.
VV_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
VV_CONFIG ?= w1
include $(VV_DIR)/configs.mk

export DESIGN_NICKNAME = vortexv_$(VV_CONFIG)
export DESIGN_NAME     = vortexv_soc_top
export PLATFORM        = sky130hd

export SYNTH_HDL_FRONTEND = slang
export VERILOG_FILES   = $(addprefix $(VV_DIR)/,$(shell cat $(VV_DIR)/files.f))
export VERILOG_DEFINES = $(VV_DEFINES)
export SDC_FILE        = $(VV_DIR)/constraint.sdc
export VV_CLOCK_PERIOD ?= $(VV_CLOCK)

VV_RAM := sky130_sram_1rw1r_64x256_8
VV_RAM_DIR := $(FLOW_HOME)/platforms/sky130ram/$(VV_RAM)
# Re-fractured LEF: same pins, same OBS union per layer, 0.91 M -> 0.13 M OBS rectangles. The
# stock LEF makes pdngen peak at ~11 GB on 16 macros, so two flow jobs cannot share the 15 GB
# container. Generated (and checked) on first use into the gitignored lef/ directory.
VV_LEF := $(VV_DIR)/lef/$(VV_RAM)_abstract.lef
$(shell test -s $(VV_LEF) || (mkdir -p $(VV_DIR)/lef && python3 -I $(VV_DIR)/../../scripts/make_abstract_lef.py $(VV_RAM_DIR)/$(VV_RAM).lef $(VV_LEF) --check >/dev/null))
export ADDITIONAL_LEFS = $(VV_LEF)
export ADDITIONAL_LIBS = $(VV_RAM_DIR)/$(VV_RAM)_TT_1p8V_25C.lib
export ADDITIONAL_GDS  = $(VV_RAM_DIR)/$(VV_RAM).gds

export DIE_AREA  = $(VV_DIE)
export CORE_AREA = $(VV_CORE)
export MACRO_PLACE_HALO ?= 40 40
export PLACE_DENSITY ?= 0.22
export TNS_END_PERCENT ?= 100
export SKIP_LAST_GASP ?= 1
