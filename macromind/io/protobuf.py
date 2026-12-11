"""Reader for Circuit Training (CT) protobuf-text netlists (``netlist.pb.txt``).

This is the format AlphaChip / Circuit Training and the TILOS MacroPlacement
repository use for their clustered benchmarks (ICCAD04 IBM suite, Ariane,
MemPool, NVDLA on NanGate45 / ASAP7 / SKY130HD). See
https://github.com/TILOS-AI-Institute/MacroPlacement/tree/main/Testcases/ICCAD04.

Format (one ``node { ... }`` block per object)::

    node {
      name: "a152/OP3"
      input: "a9686/IP3"          # sinks of the net this pin drives
      attr { key: "type"  value { placeholder: "MACRO_PIN" } }
      attr { key: "macro_name" value { placeholder: "a152" } }
      attr { key: "x_offset" value { f: 0.21 } }   # from the macro centre, um
      ...
    }

Node types: ``MACRO`` (hard macro, centre ``x``/``y``, ``width``/``height``,
``orientation``), ``MACRO_PIN`` (its pins), ``macro`` (soft macro = std-cell
cluster), ``macro_pin`` (its pins), ``PORT`` (I/O at ``x``/``y``). A net is a
driver pin plus its ``input`` list; an optional ``weight`` attribute on the
driver weights the net.

The canvas comes from the companion ``initial.plc`` header (``Width``,
``Height``, ``Routes per micron``). Soft macros become cluster
:class:`~macromind.core.design.Cell` objects (``is_cluster=True``) at their
initial (RePlAce) positions; the env's cluster pass re-places them anyway.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..core.design import Cell, Design, Macro, Net, PinRef, Port, Row, Site
from ..core.geometry import Orient, Rect

_STR = re.compile(r'^\s*(name|input):\s*"(.*)"\s*$')
_KEY = re.compile(r'^\s*key:\s*"(.*)"\s*$')
_VAL = re.compile(r'^\s*(placeholder|f|i|s):\s*"?([^"]*)"?\s*$')


def iter_nodes(path: str | Path):
    """Yield ``(name, inputs, attrs)`` for every ``node`` block (streaming)."""
    name, inputs, attrs, key = None, [], {}, None
    depth = 0
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if depth == 0:
                if s.startswith("node"):
                    name, inputs, attrs, key = None, [], {}, None
                    depth = 1
                continue
            if s.endswith("{"):
                depth += 1
                continue
            if s == "}":
                depth -= 1
                if depth == 0:
                    yield name, inputs, attrs
                continue
            m = _STR.match(s)
            if m:
                if m.group(1) == "name":
                    name = m.group(2)
                else:
                    inputs.append(m.group(2))
                continue
            m = _KEY.match(s)
            if m:
                key = m.group(1)
                continue
            m = _VAL.match(s)
            if m and key is not None:
                kind, v = m.groups()
                attrs[key] = float(v) if kind == "f" else (int(v) if kind == "i" else v)
                key = None


def read_plc_header(path: str | Path) -> dict:
    """Canvas and routing parameters from a CT ``.plc`` header."""
    out: dict = {}
    pat = {
        "width": r"#\s*Width\s*:\s*([\d.]+)\s+Height\s*:\s*([\d.]+)",
        "grid": r"#\s*Columns\s*:\s*(\d+)\s+Rows\s*:\s*(\d+)",
        "routes": r"#\s*Routes per micron, hor\s*:\s*([\d.]+)\s+ver\s*:\s*([\d.]+)",
    }
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            for k, p in pat.items():
                m = re.match(p, line)
                if m:
                    out[k] = (float(m.group(1)), float(m.group(2)))
    if "width" not in out:
        raise ValueError(f"{path}: no 'Width : .. Height : ..' header line")
    return out


def read_ct_netlist(netlist: str | Path, plc: str | Path | None = None, *, name: str | None = None,
                    dbu_per_micron: int = 1000, snap_steps: int = 400) -> Design:
    """Read a CT ``netlist.pb.txt`` (+ ``initial.plc`` for the canvas) into a :class:`Design`.

    The snap grid (site width / row height) is ``canvas / snap_steps`` so the
    legaliser works at a resolution well below one 32x32 grid cell.
    """
    netlist = Path(netlist)
    plc = Path(plc) if plc else netlist.with_name("initial.plc")
    hdr = read_plc_header(plc)
    W_um, H_um = hdr["width"]
    D = dbu_per_micron

    def q(v: float) -> int:
        return int(round(v * D))

    macros: list[Macro] = []
    cells: list[Cell] = []
    ports: list[Port] = []
    owner: dict[str, tuple[str, str, bool]] = {}  # pin node -> (object, pin, is_port)
    objs: dict[str, Macro] = {}
    pins_raw: list[tuple[str, str, float, float]] = []
    drivers: list[tuple[str, list[str], float]] = []
    for nname, inputs, a in iter_nodes(netlist):
        t = a.get("type")
        if nname is None or t is None:
            continue
        if t in ("MACRO", "macro"):
            w, h = q(a["width"]), q(a["height"])
            x, y = q(a["x"]) - w // 2, q(a["y"]) - h // 2
            if t == "MACRO":
                o = int(Orient.parse(str(a.get("orientation", "N"))))
                m = Macro(nname, w, h, x, y, o, False, True, nname, {})
                macros.append(m)
            else:
                m = Cell(nname, w, h, x, y, int(Orient.N), False, True, nname, {})
                m.is_cluster = True
                cells.append(m)
            objs[nname] = m
        elif t in ("MACRO_PIN", "macro_pin"):
            pins_raw.append((nname, str(a["macro_name"]), float(a.get("x_offset", 0.0)), float(a.get("y_offset", 0.0))))
            if inputs:
                drivers.append((nname, inputs, float(a.get("weight", 1.0))))
        elif t == "PORT":
            ports.append(Port(nname, float(q(a["x"])), float(q(a["y"]))))
            owner[nname] = (nname, "", True)
            if inputs:
                drivers.append((nname, inputs, float(a.get("weight", 1.0))))
    for pname, mname, xo, yo in pins_raw:
        m = objs.get(mname)
        if m is None:
            continue
        short = pname.rsplit("/", 1)[-1] if "/" in pname else pname
        if short in m.pins:
            short = pname
        # CT offsets are from the macro centre in the N orientation; ours are from the lower-left.
        m.pins[short] = (xo * D + m.width / 2, yo * D + m.height / 2)
        owner[pname] = (mname, short, False)
    nets: list[Net] = []
    for drv, sinks, wgt in drivers:
        refs = [PinRef(*owner[p]) for p in [drv, *sinks] if p in owner]
        if len(refs) >= 2:
            nets.append(Net(f"n_{drv}", refs, wgt))
    Wd, Hd = q(W_um), q(H_um)
    die = Rect(0, 0, Wd, Hd)
    sw = max(1, Wd // snap_steps)
    rh = max(1, Hd // snap_steps)
    n_rows = Hd // rh
    rows = [Row(f"row{k}", "ct_site", 0, k * rh, Wd // sw, 1, sw, 0, int(Orient.N)) for k in range(n_rows)]
    hr, vr = hdr.get("routes", (10.0, 10.0))
    d = Design(name or netlist.parent.name, D, die, Rect(0, 0, (Wd // sw) * sw, n_rows * rh), Site("ct_site", sw, rh), rows,
               macros, cells, ports, nets)
    d.hroutes_per_micron, d.vroutes_per_micron = hr, vr
    d.meta.update(source="ct-protobuf", netlist=str(netlist), grid=hdr.get("grid"))
    return d
