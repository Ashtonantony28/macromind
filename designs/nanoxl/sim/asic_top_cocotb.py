"""NanoXL upstream end-to-end bench (tests/rtl/top_cocotb.py, golden model included) on the MacroMind
ASIC buffer configuration. The only change: the compiler's HwConfig gets the buffer capacities of
the RTL instance (env TOP_BUF_KB = "abuf,wbuf,acc,kvbuf" in KiB; PBUF stays TOP_PBUF_KB) instead of
upstream's hard-coded KV260 sizes, so programs fit the smaller ASIC buffers."""
import os

import top_cocotb
from nanoxl.hwconfig import KiB

_abuf, _wbuf, _acc, _kv = (int(x) for x in os.environ["TOP_BUF_KB"].split(","))


def top_hw(n, l, kv_onchip, pbuf_kb=32):
    return top_cocotb.KV260.with_(array_n=n, lanes=l, kv_onchip=kv_onchip, abuf=_abuf * KiB,
                                  wbuf=_wbuf * KiB, acc=_acc * KiB, pbuf=pbuf_kb * KiB, kvbuf=_kv * KiB)


top_cocotb.top_hw = top_hw
top_tiny = top_cocotb.top_tiny  # noqa: E305  (the cocotb test, now using the patched top_hw)
