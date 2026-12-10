#!/usr/bin/env python3
"""Run Vortex-V's SoC tests and a whole-SoC ISS co-sim on the MacroMind macro variant:
upstream RTL (designs/vortexv/upstream at UPSTREAM_PIN) with rtl/fpga/vortex_ram.sv
replaced by designs/vortexv/rtl/vortex_ram.sv and the sky130 OpenRAM macro model.

    python3 designs/vortexv/sim/run_sim.py                 # every config, every job
    python3 designs/vortexv/sim/run_sim.py w1 --jobs hello cosim
    python3 designs/vortexv/sim/run_sim.py w1 --mutant byte_mask   # must FAIL

Jobs:  hello   upstream verif/soc/test_soc.py::soc_hello (sw/hello: UART, Xmlacc, CSRs, timer irq)
       capcmp  upstream verif/soc/test_soc.py::soc_capcmp (sw/capcmp, CAPCMP=1: external irq)
       cosim   designs/vortexv/sim/soc_cosim.py: random programs (default + xm mixes),
               lockstep with upstream's ISS, data region + mirror check
Exit code 0 only if every job passes (with --mutant: the summary says which failed).
"""
import argparse
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parent
UP = D / "upstream"
MACRO_MODEL = D.parent / "spikemesh" / "sim" / "sky130_sram_1rw1r_64x256_8.v"
WRAPPER = D / "rtl" / "vortex_ram.sv"

# SoC parameters per config. WIDTH=1 (see vortex_ram.sv: one fetch word per cycle).
CONFIGS = {
    # the hardened configuration (designs/vortexv/config.mk)
    "w1": dict(CORE_OOO=1, WIDTH=1, SPEC_BRANCHES=1, LSQ=1, XM_LATENCY=3, SYNC_MEM=1),
    # the plain out-of-order core on block-RAM memory
    "w1_min": dict(CORE_OOO=1, WIDTH=1, SYNC_MEM=1),
}
CC_PRESC = 4          # upstream test_soc.py CC_PRESC
CLKS_PER_BIT = 4      # upstream test_soc.py CLKS_PER_BIT

# Mutants of the wrapper: (regex, replacement[, count=1; 0 = every match]).
# Each must make at least one job fail.
MUTANTS = {
    # stores never reach the fetch mirror
    "no_fetch_mirror": (r"\.csb0   \(!wsel\),(\s+\.web0   \(1'b0\),\s+\.wmask0 \(be\),\s+\.addr0  \(dw\[M_AW-1:0\]\),"
                        r"\s+\.din0   \(wshift\),\s+\.dout0  \(\),\s+\.clk1   \(clk\),\s+\.csb1   \(!\(fbank)",
                        r".csb0   (1'b1),\1"),
    # write every byte of the word, ignoring the size/offset byte enables
    "byte_mask": (r"\.wmask0 \(be\)", ".wmask0 ({NB{1'b1}})", 0),
    # pick the data macro with this cycle's bank select instead of the registered one
    "dbank_unregistered": (r"assign dword  = ddout\[dbank_q\];", "assign dword  = ddout[dbank];"),
    # shift load data by this cycle's byte offset instead of the load's
    "dofs_unregistered": (r"\(dword >> \{dofs_q, 3'b000\}\)", "(dword >> {dofs, 3'b000})"),
    # pick the fetch half with this cycle's pc bit instead of the registered one
    "fhalf_unregistered": (r"assign idata0 = fhi_q \?", "assign idata0 = iaddr0[2] ?"),
}


def srcs(wrapper):
    def flist(f):
        return [str(UP / ln.strip()) for ln in (UP / f).read_text().splitlines()
                if ln.strip() and not ln.strip().startswith("//")]
    soc = [s for s in flist("rtl/soc/files.f") if not s.endswith("rtl/fpga/vortex_ram.sv")]
    return flist("rtl/core/files.f") + [str(wrapper), str(MACRO_MODEL)] + soc


def mutate(name, bdir):
    rx, rep, *cnt = MUTANTS[name]
    txt = WRAPPER.read_text()
    new, n = re.subn(rx, rep, txt, count=cnt[0] if cnt else 1)
    assert n >= 1, f"mutant {name} did not apply"
    out = bdir / f"vortex_ram_{name}.sv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(new)
    return out


def run_job(cfg, job, mutant=None):
    from cocotb_tools.runner import get_results, get_runner
    params = dict(CONFIGS[cfg])
    tag = f"{cfg}_{job}" + (f"_{mutant}" if mutant else "")
    bdir = HERE / "sim_build" / tag
    wrapper = mutate(mutant, bdir) if mutant else WRAPPER
    sys.path[:0] = [str(UP / "sw"), str(UP / "verif" / "core"), str(UP / "verif" / "crv"), str(UP)]
    pypath = [str(HERE), str(UP / "verif" / "soc"), str(UP / "verif" / "core"),
              str(UP / "verif" / "crv"), str(UP), str(UP / "sw")]
    os.environ["PYTHONPATH"] = os.pathsep.join(pypath + [os.environ.get("PYTHONPATH", "")])
    runner = get_runner("icarus")
    cases = []
    if job in ("hello", "capcmp"):
        from build import build                     # upstream sw/build.py
        prog = "hello" if job == "hello" else "capcmp"
        hexf = build(prog, bdir / "sw")
        params.update(CLKS_PER_BIT=CLKS_PER_BIT, INIT_FILE=f'"{hexf}"')
        if job == "capcmp":
            params.update(CAPCMP=1, CAP_PRESC=CC_PRESC)
        module, tdir = "test_soc", UP / "verif" / "soc"
        cases = [(f"soc_{prog}", {})]
    elif job == "cosim":
        module, tdir = "soc_cosim", HERE
        seeds = os.environ.get("VV_SEEDS", "0-24")
        cases = [("soc_random_cosim", {"VV_MIX": "default", "VV_SEEDS": seeds}),
                 ("soc_random_cosim", {"VV_MIX": "xm", "VV_SEEDS": seeds}),
                 ("soc_fetch_collisions_zero", {})]
    else:
        raise SystemExit(f"unknown job {job}")
    runner.build(sources=srcs(wrapper), hdl_toplevel="vortex_soc", build_dir=str(bdir),
                 parameters=params, defines={"MACROMIND_SIM": 1}, always=True,
                 timescale=("1ns", "1ps"))
    fails = 0
    if job == "cosim":
        # one simulator run so the collision counter covers every program
        env = {"VV_SEEDS": cases[0][1]["VV_SEEDS"], "VV_MIX": "default"}
        xml = bdir / "results_cosim_default.xml"
        runner.test(hdl_toplevel="vortex_soc", test_module=module, test_dir=str(tdir),
                    build_dir=str(bdir), extra_env=env, results_xml=str(xml),
                    testcase=["soc_random_cosim", "soc_bank_sweep", "soc_fetch_collisions_zero"],
                    timescale=("1ns", "1ps"))
        n, f = get_results(xml)
        fails += f
        env = dict(env, VV_MIX="xm")
        xml = bdir / "results_cosim_xm.xml"
        runner.test(hdl_toplevel="vortex_soc", test_module=module, test_dir=str(tdir),
                    build_dir=str(bdir), extra_env=env, results_xml=str(xml),
                    testcase=["soc_random_cosim", "soc_fetch_collisions_zero"],
                    timescale=("1ns", "1ps"))
        n2, f2 = get_results(xml)
        n, fails = n + n2, fails + f2
    else:
        xml = bdir / f"results_{job}.xml"
        runner.test(hdl_toplevel="vortex_soc", test_module=module, test_dir=str(tdir),
                    build_dir=str(bdir), testcase=cases[0][0], results_xml=str(xml),
                    timescale=("1ns", "1ps"))
        n, fails = get_results(xml)
    return n, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--jobs", nargs="+", default=["hello", "capcmp", "cosim"])
    ap.add_argument("--mutant", choices=list(MUTANTS))
    a = ap.parse_args()
    assert (UP / "rtl").is_dir(), "upstream missing: scripts/run_vortexv.sh fetch"
    rows, bad = [], 0
    for cfg in a.configs:
        for job in a.jobs:
            try:
                n, f = run_job(cfg, job, a.mutant)
            except Exception as e:          # build or runner error counts as a failure
                n, f = 1, 1
                print(f"[run_sim] {cfg}/{job}: {type(e).__name__}: {e}")
            rows.append((cfg, job, n, f))
            bad += f > 0
    print("\n[run_sim] summary" + (f" (mutant {a.mutant})" if a.mutant else ""))
    for cfg, job, n, f in rows:
        print(f"  {cfg:8s} {job:7s} tests={n} FAIL={f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
