# MacroMind harness adapter: Vortex-V SoC macro variant, config w1 (16 sky130 OpenRAM macros).
# Lets the harness address it as sky130hd/vortexv_w1 without editing designs/vortexv.
# macromind-digest: designs/vortexv
export VV_CONFIG = w1
include $(dir $(lastword $(MAKEFILE_LIST)))../../../../../designs/vortexv/config.mk
