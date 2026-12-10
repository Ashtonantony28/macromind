"""NanoXL accelerator macro variant (designs/nanoxl).

Fast tests check the pin, the macro arithmetic in configs.mk against the RTL wrapper and the sim
configs, and that the OpenRAM views exist; `eda` tests run upstream's end-to-end decode bench on
the variant (plus the wrapper mutants) and count macros in an ORFS netlist if one exists.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NX = ROOT / "designs" / "nanoxl"
FLOW = ROOT / "tools" / "ORFS" / "flow"
RAM = "sky130_sram_1rw1r_128x256_8"
ROWS = 256
BUFS = ("ABUF", "WBUF", "ACC", "PBUF", "KV")

needs_upstream = pytest.mark.skipif(not (NX / "upstream" / "rtl").is_dir(),
                                    reason="upstream not cloned: scripts/run_nanoxl.sh fetch")


def config_params(cfg: str) -> dict[str, int]:
    txt = (NX / "configs.mk").read_text()
    block = txt.split(f"($(NX_CONFIG),{cfg})", 1)[1].split("else", 1)[0].replace("\\\n", " ")
    line = re.search(r"NX_PARAMS := (.*)", block).group(1)
    return {k: int(v) for k, v in (kv.split("=") for kv in line.split())}


def widest_port(p: dict[str, int]) -> int:
    # nanoxl_top: VEC ports VP lines, array A/W ports ceil(N/16), array ACC ports N/4
    return max(p["VP"], (p["N"] + 15) // 16, p["N"] // 4)


def expected_macros(p: dict[str, int]) -> int:
    nb = p.get("NB") or 2 * widest_port(p)
    total = 0
    for b in BUFS:
        depth = p[f"{b}_LINES"] // nb
        assert depth % ROWS == 0, f"{b}: {depth}-row banks do not map onto {ROWS}-word macros"
        total += nb * depth // ROWS
    return total


def test_pin_file():
    pin = (NX / "UPSTREAM_PIN").read_text().strip()
    assert re.fullmatch(r"[0-9a-f]{40}", pin)
    if (NX / "upstream" / ".git").is_dir():
        head = subprocess.run(["git", "-C", str(NX / "upstream"), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        assert head == pin


def test_asic40_is_forty_macros():
    assert expected_macros(config_params("asic40")) == 40


def test_sim_config_matches_orfs_config():
    src = (NX / "sim" / "run_sim.py").read_text()
    # the asic40 parameters in run_sim.py are the ones ORFS hardens
    m = re.search(r'"asic40": \(dict\((.*?)\), "([\d,]+)", (\d+)\)', src, re.S)
    sim = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m.group(1))}
    assert sim == config_params("asic40")
    assert int(m.group(3)) == expected_macros(sim)
    # compiler capacities (KiB) = RTL buffer lines x 16 B
    kb = [int(x) for x in m.group(2).split(",")]
    assert kb == [sim[f"{b}_LINES"] * 16 // 1024 for b in ("ABUF", "WBUF", "ACC", "KV")]


def test_wrapper_uses_the_macro():
    src = (NX / "rtl" / "spad_bank.sv").read_text()
    assert RAM in src and "module spad_bank" in src
    for port in ("clk0", "csb0", "web0", "wmask0", "addr0", "din0", "clk1", "csb1", "addr1", "dout1"):
        assert f".{port}(" in src
    model = (NX / "sim" / "sky130_sram_1rw1r_models.v").read_text()
    assert f"module {RAM}" in model and "$fatal" in model


def test_macro_views_exist_in_platform():
    d = FLOW / "platforms" / "sky130ram" / RAM
    if not d.is_dir():
        pytest.skip("toolchain not installed")
    for ext in (".lef", ".gds", "_TT_1p8V_25C.lib"):
        assert (d / f"{RAM}{ext}").exists()


def _verilator():
    return shutil.which("verilator") or Path("/opt/verilator/bin/verilator").exists()


@pytest.mark.eda
@pytest.mark.slow
@needs_upstream
@pytest.mark.skipif(not _verilator(), reason="needs Verilator >= 5.036")
def test_decode_bit_exact_and_mutants():
    for args in (["asic40", "rb2"], ["--mutants"]):
        r = subprocess.run([sys.executable, str(NX / "sim" / "run_sim.py"), *args],
                           capture_output=True, text=True, timeout=3600)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


@pytest.mark.eda
def test_orfs_synth_macro_count_if_run():
    hits = 0
    for base in (ROOT / "runs" / "orfs" / "nanoxl", FLOW):
        net = base / "results" / "sky130hd" / "nanoxl_asic40" / "base" / "1_synth.v"
        if net.exists():
            hits += 1
            assert len(re.findall(rf"^\s*{RAM}\s", net.read_text(), re.M)) == 40
    if not hits:
        pytest.skip("no ORFS nanoxl synthesis results; run scripts/run_nanoxl.sh asic40 synth")
