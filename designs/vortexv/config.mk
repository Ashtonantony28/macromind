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
export ADDITIONAL_LEFS = $(VV_RAM_DIR)/$(VV_RAM).lef
export ADDITIONAL_LIBS = $(VV_RAM_DIR)/$(VV_RAM)_TT_1p8V_25C.lib
export ADDITIONAL_GDS  = $(VV_RAM_DIR)/$(VV_RAM).gds

export DIE_AREA  = $(VV_DIE)
export CORE_AREA = $(VV_CORE)
export MACRO_PLACE_HALO ?= 40 40
export PLACE_DENSITY ?= 0.45
export TNS_END_PERCENT ?= 100
export SKIP_LAST_GASP ?= 1
