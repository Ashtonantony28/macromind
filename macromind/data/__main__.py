"""Build the multi-design dataset used by :mod:`macromind.place.multitrain`.

Sources (all open):

* **ICCAD04 IBM suite** (ibm01-ibm18 without ibm05, which has no macros) and the
  **Ariane133/136, MemPool tile and NVDLA partition_c** netlists on NanGate45,
  ASAP7 and SKY130HD, as clustered Circuit Training protobufs from the TILOS
  MacroPlacement repository (``Testcases/ICCAD04`` and
  ``Flows/<PDK>/<design>/netlist/output_CT_Grouping``).
* **Synthetic** designs from :func:`macromind.core.synthetic.generate_synthetic`
  (the v1 training distribution).

Usage::

    git clone --filter=blob:none --sparse https://github.com/TILOS-AI-Institute/MacroPlacement tilos
    git -C tilos sparse-checkout set --no-cone '/Testcases/ICCAD04/*/netlist.pb.txt' '/Testcases/ICCAD04/*/initial.plc' \\
        '/Flows/*/*/netlist/output_CT_Grouping/netlist.pb.txt' '/Flows/*/*/netlist/output_CT_Grouping/initial.plc'
    python -m macromind.data build --tilos tilos --out data/ct --synthetic 16
    python -m macromind.data split --out data/split.json      # writes the fixed train/test split

Each design is written as ``<name>.pkl.gz`` (a pickled :class:`Design`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PDK = {"NanGate45": "ng45", "ASAP7": "asap7", "SKY130HD": "sky130hd"}

#: Held out from training: the whole Ariane family (5 netlist/PDK variants, never seen in any PDK) and 3 IBM designs.
TEST = ["ariane133_ng45", "ariane133_sky130hd", "ariane136_ng45", "ariane136_asap7", "ariane136_sky130hd", "ibm03", "ibm09", "ibm15"]


def tilos_sources(root: Path) -> list[tuple[str, Path]]:
    out = []
    for p in sorted((root / "Testcases" / "ICCAD04").glob("*/netlist.pb.txt")):
        out.append((p.parent.name, p))
    for p in sorted((root / "Flows").glob("*/*/netlist/output_CT_Grouping/netlist.pb.txt")):
        pdk, design = p.parts[-5], p.parts[-4]
        out.append((f"{design}_{PDK.get(pdk, pdk.lower())}", p))
    return out


def _one(args):
    name, path, out = args
    from ..io.protobuf import read_ct_netlist

    d = read_ct_netlist(path, name=name)
    with gzip.open(Path(out) / f"{name}.pkl.gz", "wb") as f:
        pickle.dump(d, f, protocol=4)
    return name, len(d.macros), len(d.cells), len(d.ports), len(d.nets)


def _synth(args):
    i, lo, hi, out = args
    import numpy as np

    from ..core.synthetic import generate_synthetic

    seed = 5000 + i
    nm = int(np.random.default_rng(seed).integers(lo, hi + 1))
    d = generate_synthetic(nm, 10 * nm, seed=seed)
    d.name = f"syn{i:02d}_m{nm}"
    with gzip.open(Path(out) / f"{d.name}.pkl.gz", "wb") as f:
        pickle.dump(d, f, protocol=4)
    return d.name, len(d.macros), len(d.cells), len(d.ports), len(d.nets)


def build(tilos: Path | None, out: Path, n_synth: int, synth_range: tuple[int, int], workers: int) -> list:
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(n, str(p), str(out)) for n, p in tilos_sources(tilos)] if tilos else []
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        rows += list(ex.map(_one, jobs))
        rows += list(ex.map(_synth, [(i, *synth_range, str(out)) for i in range(n_synth)]))
    manifest = {r[0]: dict(macros=r[1], clusters=r[2], ports=r[3], nets=r[4]) for r in rows}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m macromind.data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tilos", type=Path, default=None, help="TILOS MacroPlacement checkout")
    b.add_argument("--out", type=Path, default=Path("data/ct"))
    b.add_argument("--synthetic", type=int, default=16)
    b.add_argument("--synthetic-range", default="8-60")
    b.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("split")
    s.add_argument("--data", type=Path, default=Path("data/ct"))
    s.add_argument("--out", type=Path, default=Path("data/split.json"))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        lo, hi = (int(v) for v in a.synthetic_range.split("-"))
        for r in build(a.tilos, a.out, a.synthetic, (lo, hi), a.workers):
            print(f"{r[0]:22s} macros {r[1]:4d} clusters {r[2]:5d} ports {r[3]:5d} nets {r[4]:6d}")
        return 0
    names = sorted(p.name.split(".")[0] for p in a.data.glob("*.pkl.gz"))
    test = [n for n in TEST if n in names]
    train = [n for n in names if n not in TEST]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"train": train, "test": test}, indent=1) + "\n")
    print(f"{len(train)} train, {len(test)} test -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
