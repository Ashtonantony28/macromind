"""Vortex-V SoC macro variant (designs/vortexv).

Fast tests check the pin, the macro arithmetic, the derived RTL, the harness adapter
and that every wrapper mutant still applies; `eda` tests run Vortex-V's SoC tests and
the whole-SoC ISS co-sim on the variant and count macros in an ORFS netlist if one
has been produced.
"""
from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VV = ROOT / "designs" / "vortexv"
FLOW = ROOT / "tools" / "ORFS" / "flow"
RAM = "sky130_sram_1rw1r_64x256_8"
ROWS, BITS = 256, 64
RAM_BYTES = 16384          # vortex_soc default RAM_BYTES
MIRRORS = 2                # fetch bank + data bank

needs_upstream = pytest.mark.skipif(not (VV / "upstream" / "rtl").is_dir(),
                                    reason="upstream not cloned: scripts/run_vortexv.sh fetch")


def _run_sim_module():
    spec = importlib.util.spec_from_file_location("vv_run_sim", VV / "sim" / "run_sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pin_file():
    pin = (VV / "UPSTREAM_PIN").read_text().strip()
    assert re.fullmatch(r"[0-9a-f]{40}", pin)
    if (VV / "upstream" / ".git").is_dir():
        head = subprocess.run(["git", "-C", str(VV / "upstream"), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        assert head == pin


def test_sixteen_macros():
    per_mirror = RAM_BYTES * 8 // BITS // ROWS
    assert per_mirror == 8 and MIRRORS * per_mirror == 16


def test_wrapper_is_drop_in():
    src = (VV / "rtl" / "vortex_ram.sv").read_text()
    assert "module vortex_ram" in src and src.count(f"{RAM} u_") == 2
    for port in ("iaddr0", "idata0", "iaddr1", "idata1", "daddr", "drdata", "dwe", "dsize", "dwdata"):
        assert re.search(rf"\b{port}\b", src)


def test_files_list_uses_wrapper_not_upstream_ram():
    files = (VV / "files.f").read_text().split()
    assert "rtl/vortex_ram.sv" in files and "rtl/vortex_ooo_core.sv" in files
    assert not any(f.endswith("rtl/fpga/vortex_ram.sv") for f in files)
    assert all((VV / f).exists() for f in files if not f.startswith("upstream/"))


def test_harness_adapter():
    cfg = ROOT / "macromind" / "harness" / "designs" / "sky130hd" / "vortexv_w1" / "config.mk"
    txt = cfg.read_text()
    assert "# macromind-digest: designs/vortexv" in txt and "VV_CONFIG = w1" in txt


def test_every_mutant_applies(tmp_path):
    mod = _run_sim_module()
    assert len(mod.MUTANTS) >= 5
    for name in mod.MUTANTS:
        out = mod.mutate(name, tmp_path)
        assert out.read_text() != (VV / "rtl" / "vortex_ram.sv").read_text(), name


@needs_upstream
def test_derived_rtl_is_current():
    r = subprocess.run([sys.executable, str(VV / "derive_rtl.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_macro_views_exist_in_platform():
    d = FLOW / "platforms" / "sky130ram" / RAM
    if not d.is_dir():
        pytest.skip("toolchain not installed")
    for ext in (".lef", ".gds", "_TT_1p8V_25C.lib"):
        assert (d / f"{RAM}{ext}").exists()


@pytest.mark.eda
@pytest.mark.slow
@needs_upstream
@pytest.mark.skipif(not (shutil.which("iverilog") and shutil.which("riscv64-unknown-elf-gcc")),
                    reason="needs iverilog and riscv64-unknown-elf-gcc")
def test_soc_sim_w1():
    r = subprocess.run([sys.executable, str(VV / "sim" / "run_sim.py"), "w1"],
                       capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


@pytest.mark.eda
@pytest.mark.slow
@needs_upstream
@pytest.mark.skipif(not shutil.which("iverilog"), reason="needs iverilog")
@pytest.mark.parametrize("mutant", ["no_fetch_mirror", "byte_mask", "dbank_unregistered",
                                    "dofs_unregistered", "fhalf_unregistered"])
def test_mutant_is_caught(mutant):
    r = subprocess.run([sys.executable, str(VV / "sim" / "run_sim.py"), "w1", "--jobs", "cosim",
                        "--mutant", mutant], capture_output=True, text=True, timeout=3600)
    assert r.returncode != 0, f"mutant {mutant} survived"


@pytest.mark.eda
def test_orfs_synth_macro_count_if_run():
    hits = 0
    for base in (ROOT / "runs" / "orfs" / "vortexv", FLOW):
        net = base / "results" / "sky130hd" / "vortexv_w1" / "base" / "1_synth.v"
        if net.exists():
            hits += 1
            assert len(re.findall(rf"^\s*{RAM}\s", net.read_text(), re.M)) == 16
    if not hits:
        pytest.skip("no ORFS vortexv synthesis results; run scripts/run_vortexv.sh w1 synth")
