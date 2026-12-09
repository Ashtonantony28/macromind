#!/usr/bin/env python3
"""Run NanoXL's own end-to-end bench (upstream tests/rtl/top_cocotb.py: real host driver over AXI,
compiled tiny W8A8 model, logits + KV cache + saturation counters bit-exact against nanoxl.golden)
on the MacroMind ASIC variant: upstream RTL with spad_bank replaced by designs/nanoxl/rtl/spad_bank.sv
and the OpenRAM macro models. Verilator only (upstream runs the decode step only on Verilator).

    python3 designs/nanoxl/sim/run_sim.py [config ...]        # default: asic40
    python3 designs/nanoxl/sim/run_sim.py --full [config ...] # whole 4-layer model, 16-token prompt + 8 decode steps
    python3 designs/nanoxl/sim/run_sim.py --mutants           # each wrapper mutant must fail

Needs upstream/ (scripts/run_nanoxl.sh fetch), Verilator >= 5.036, cocotb 2.x, cocotbext-axi, torch.
"""
import os
import shutil
import sys
from pathlib import Path

from cocotb_tools.runner import get_results, get_runner

HERE = Path(__file__).resolve().parent
D = HERE.parent
UP = D / "upstream"

CTRL = ["fifo_sync", "cmd_fields", "cmd_decode", "cmd_ring_ptr", "cmd_fetch", "sem_unit", "cmd_queue",
        "cmd_proc", "dma_realign", "dma_engine", "csr_axil", "ctrl_top"]
ARRAY = ["pe", "skew", "systolic_array", "scratchpad", "array_ctrl", "array_seq_rd", "array_seq"]
VEC = ["lut_rom", "sfu_exp2", "sfu_recip", "sfu_rsqrt", "sfu_elem", "srdhm", "sat_counter", "softmax",
       "layernorm", "sfu", "requant", "vec_alu", "vec_reduce", "vec_unit", "sfu_vec", "vec_seq_walk",
       "vec_seq_rd", "vec_seq_wr", "pbuf_loader", "vec_seq"]


def sources():
    up = [UP / "rtl" / f"{m}.sv" for m in CTRL + ARRAY + VEC + ["buf_spad", "nanoxl_top"]]
    return [HERE / "sky130_sram_1rw1r_models.v", D / "rtl" / "spad_bank.sv"] + up


# name: (nanoxl_top parameters, compiler buffer KiB "abuf,wbuf,acc,kvbuf", macros)
# Lines are 16 bytes; NB = 0 means upstream's default (2 x widest port = 8 here).
CONFIGS = {
    # the hardened configuration: 5 buffers x 2048 lines x 8 banks -> 40 macros of 128x256
    "asic40": (dict(N=8, L=4, VP=4, ABUF_LINES=2048, WBUF_LINES=2048, ACC_LINES=2048, PBUF_LINES=2048,
                    KV_LINES=2048, MAXB=64, LDF=128, NSLOT=2, NG=2), "32,32,32,32", 40),
    # simulation-only: 4096-line buffers, two macro row banks per bank (exercises the row select)
    "rb2": (dict(N=8, L=4, VP=4, ABUF_LINES=4096, WBUF_LINES=4096, ACC_LINES=4096, PBUF_LINES=4096,
                 KV_LINES=4096), "64,64,64,64", 80),
    # 64-bit macro columns (two sky130_sram_1rw1r_64x256_8 per row bank), asic40 sizes
    "asic40_w64": (dict(N=8, L=4, VP=4, ABUF_LINES=2048, WBUF_LINES=2048, ACC_LINES=2048, PBUF_LINES=2048,
                        KV_LINES=2048), "32,32,32,32", 80),
}
# upstream test_top_smoke + decode step (what CI's verilator-fast job runs), on the ASIC sizes
SMOKE = dict(TOP_BUNDLE="w8a8", TOP_LAYERS=1, TOP_PROMPT=2, TOP_DECODE=1, TOP_PBUF_KB=10)
MUTANTS = {1: ("rb2", "read data selected by the current read row bank instead of the registered one"),
           2: ("asic40", "write mask ignored (every byte written)"),
           3: ("rb2", "write row-bank select ignored (every row bank written)")}


def run(name, mutant=0, extra=None):
    for pth in (str(UP), str(UP / "tests" / "rtl")):     # the cocotb runner passes sys.path on
        if pth not in sys.path:
            sys.path.insert(0, pth)
    if Path("/opt/verilator/bin").exists() and "/opt/verilator/bin" not in os.environ["PATH"]:
        os.environ["PATH"] = "/opt/verilator/bin:" + os.environ["PATH"]
    params, kb, _ = CONFIGS[name]
    defines = {}
    if name.endswith("_w64"):
        defines["NANOXL_MACRO_W"] = 64
    if mutant:
        defines["NANOXL_MUTANT"] = mutant
    tag = name + (f"_m{mutant}" if mutant else "")
    bdir = HERE / "sim_build" / tag
    if bdir.exists():
        shutil.rmtree(bdir)
    runner = get_runner("verilator")
    runner.build(sources=[str(s) for s in sources()], hdl_toplevel="nanoxl_top", build_dir=str(bdir),
                 parameters=params, defines=defines, timescale=("1ns", "1ps"),
                 build_args=["-Wno-fatal", "--assert", "-j", os.environ.get("NUM_CORES", "4")], always=True)
    env = {**SMOKE, "TOP_N": params["N"], "TOP_L": params["L"], "TOP_VP": params["VP"], "TOP_BUF_KB": kb,
           **(extra or {})}
    xml = bdir / "results.xml"
    runner.test(hdl_toplevel="nanoxl_top", test_module="asic_top_cocotb", build_dir=str(bdir),
                test_dir=str(HERE), extra_env={k: str(v) for k, v in env.items()}, results_xml=str(xml),
                timescale=("1ns", "1ps"))
    n, f = get_results(xml)
    ok = bool(n) and not f
    layers = env["TOP_LAYERS"] or "all 4"
    print(f"[{tag}] top_tiny {env['TOP_BUNDLE']} layers={layers} prefill={env['TOP_PROMPT']} "
          f"decode={env['TOP_DECODE']} kv={env.get('TOP_KV', 'onchip')}: {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    assert UP.is_dir(), "upstream/ missing: run scripts/run_nanoxl.sh fetch"
    args = sys.argv[1:]
    if args[:1] == ["--mutants"]:
        ids = [int(a) for a in args[1:]] or list(MUTANTS)
        caught = 0
        for m in ids:
            cfg, what = MUTANTS[m]
            try:
                ok = run(cfg, mutant=m)
            except SystemExit:
                ok = False
            print(f"[mutant {m}] {what}: {'CAUGHT' if not ok else 'SURVIVED'}", flush=True)
            caught += not ok
        sys.exit(0 if caught == len(ids) else 1)
    if args[:1] == ["--full"]:
        # whole 4-layer model: 16-token reference prompt + 8 greedy decode steps (tokens == golden_ref.json);
        # the on-chip KV cache of all 4 layers needs 128 KiB, so the KV cache lives in DDR (upstream TOP_KV=ddr)
        full = dict(TOP_LAYERS=0, TOP_PROMPT=16, TOP_DECODE=8, TOP_PBUF_KB=32, TOP_KV="ddr")
        sys.exit(0 if all(run(n, extra=full) for n in (args[1:] or ["asic40"])) else 1)
    sys.exit(0 if all(run(n) for n in (args or ["asic40"])) else 1)
