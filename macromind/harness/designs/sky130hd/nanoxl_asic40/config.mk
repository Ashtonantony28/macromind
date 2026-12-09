# MacroMind harness adapter: NanoXL accelerator macro variant, config asic40 (40 sky130 OpenRAM macros).
# Lets the harness address it as sky130hd/nanoxl_asic40 without editing designs/nanoxl.
# macromind-digest: designs/nanoxl
export NX_CONFIG = asic40
include $(dir $(lastword $(MAKEFILE_LIST)))../../../../../designs/nanoxl/config.mk
