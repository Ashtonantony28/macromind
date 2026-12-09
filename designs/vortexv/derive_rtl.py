#!/usr/bin/env python3
"""Derive the MacroMind copy of Vortex-V RTL that the synthesis front end needs.

Upstream (designs/vortexv/upstream/, pinned in UPSTREAM_PIN) is never edited. The
derived file is produced by exact, asserted text substitutions:

  rtl/vortex_ooo_core.sv  the simulation-only RAT check (`always` block with $fatal,
                          "ignored by synthesis" per its comment) is wrapped in
                          `ifndef SYNTHESIS`: yosys-slang cannot elaborate $fatal in
                          procedural code. Behaviour in synthesis is identical.

Usage: python3 designs/vortexv/derive_rtl.py [--check]
  --check  exit 1 if the derived file differs from what would be generated.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = HERE / "upstream" / "rtl" / "core"
OUT = HERE / "rtl"

START = "  // verilator lint_off BLKSEQ\n  always @(posedge clk) begin\n    // With nothing in flight"
END = "  // verilator lint_on BLKSEQ\n"


def derive_ooo_core() -> str:
    t = (UP / "vortex_ooo_core.sv").read_text()
    assert t.count(START) == 1 and t.count(END) == 1, "upstream sim-only block changed"
    i, j = t.index(START), t.index(END) + len(END)
    t = t[:i] + "`ifndef SYNTHESIS\n" + t[i:j] + "`endif\n" + t[j:]
    banner = ("// DERIVED by designs/vortexv/derive_rtl.py from upstream rtl/core/vortex_ooo_core.sv\n"
              "// (Vortex-V, commit in designs/vortexv/UPSTREAM_PIN). Do not edit by hand.\n"
              "// MacroMind change: simulation-only RAT check guarded by `ifndef SYNTHESIS.\n")
    return banner + t


def main() -> int:
    files = {"vortex_ooo_core.sv": derive_ooo_core()}
    bad = 0
    for name, text in files.items():
        p = OUT / name
        if "--check" in sys.argv:
            if not p.exists() or p.read_text() != text:
                print(f"stale: {p}")
                bad = 1
        else:
            p.write_text(text)
            print(f"wrote {p}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
