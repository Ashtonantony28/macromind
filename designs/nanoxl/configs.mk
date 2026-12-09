# Per-configuration knobs for designs/nanoxl/config.mk (nanoxl_top parameters go in as slang -G).
# Macro: sky130_sram_1rw1r_128x256_8 (128-bit word = one 16-byte NanoXL line, 256 words, 1141.72 x 632.475 um).
# A buffer of LINES lines in NB banks is NB * (LINES / NB / 256) macros. N=8, L=4, VP=4 is ADR-006's
# KV260 build; NB defaults to 2 x the widest port (4 lines) = 8. Smaller buffers do not work: the
# compiler needs 32 KiB of KVBUF for the tiny model's on-chip KV cache (ctx 256).
ifeq ($(NX_CONFIG),asic40)
  # 5 buffers (ABUF, WBUF, ACC, PBUF, KVBUF) x 2048 lines (32 KiB) x 8 banks of 256 -> 40 macros, 160 KiB
  # Remaining flop memories trimmed for an ASIC (each still bit-exact in sim/run_sim.py): DMA bursts of
  # 64 beats with a 2-burst load FIFO (MAXB/LDF 256/512 -> 64/128: 2 x 64 Kbit -> 2 x 16 Kbit of flops),
  # 2 LN parameter slots and 2 GELU table slots (residency caches; 16 and 4 upstream) -> ~300 Kbit fewer flops.
  NX_PARAMS := N=8 L=4 VP=4 ABUF_LINES=2048 WBUF_LINES=2048 ACC_LINES=2048 PBUF_LINES=2048 KV_LINES=2048 \
               MAXB=64 LDF=128 NSLOT=2 NG=2
  NX_DIE ?= 0 0 7800 7800
  NX_CORE ?= 20 20 7780 7780
else
  $(error unknown NX_CONFIG=$(NX_CONFIG))
endif
NX_CLOCK ?= 20.0
