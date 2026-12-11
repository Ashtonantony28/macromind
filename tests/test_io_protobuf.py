"""CT protobuf-text reader (macromind.io.protobuf) on a hand-written netlist with known answers."""

import numpy as np
import pytest

from macromind.io.protobuf import iter_nodes, read_ct_netlist, read_plc_header

PLC = """# Placement file for Circuit Training
# Columns : 4  Rows : 4
# Width : 100.000  Height : 80.000
# Routes per micron, hor : 11.5  ver : 12.5
0 10 10 N 0
"""


def _node(name, typ, inputs=(), **attrs):
    lines = ["node {", f'  name: "{name}"']
    lines += [f'  input: "{i}"' for i in inputs]
    attrs = {"type": typ, **attrs}
    for k, v in attrs.items():
        val = f'placeholder: "{v}"' if isinstance(v, str) else f"f: {v}"
        lines += ["  attr {", f'    key: "{k}"', "    value {", f"      {val}", "    }", "  }"]
    lines.append("}")
    return "\n".join(lines)


NETLIST = "\n".join([
    _node("__metadata__", "unused"),
    _node("P0", "PORT", inputs=["M0/A"], x=0.0, y=40.0, side="LEFT"),
    _node("M0", "MACRO", width=20.0, height=10.0, x=30.0, y=30.0, orientation="N"),
    _node("M0/A", "MACRO_PIN", macro_name="M0", x_offset=-5.0, y_offset=2.0, x=25.0, y=32.0),
    _node("M0/Z", "MACRO_PIN", inputs=["G0/I", "P0"], macro_name="M0", x_offset=10.0, y_offset=0.0, x=40.0, y=30.0, weight=2.0),
    _node("G0", "macro", width=4.0, height=6.0, x=70.0, y=50.0),
    _node("G0/I", "macro_pin", macro_name="G0", x_offset=0.0, y_offset=0.0, x=70.0, y=50.0),
])


@pytest.fixture()
def ct(tmp_path):
    (tmp_path / "netlist.pb.txt").write_text(NETLIST + "\n")
    (tmp_path / "initial.plc").write_text(PLC)
    return tmp_path


def test_plc_header(ct):
    h = read_plc_header(ct / "initial.plc")
    assert h["width"] == (100.0, 80.0)
    assert h["grid"] == (4.0, 4.0)
    assert h["routes"] == (11.5, 12.5)


def test_iter_nodes_types(ct):
    types = [a.get("type") for _, _, a in iter_nodes(ct / "netlist.pb.txt")]
    assert types == ["unused", "PORT", "MACRO", "MACRO_PIN", "MACRO_PIN", "macro", "macro_pin"]


def test_read_ct_netlist(ct):
    d = read_ct_netlist(ct / "netlist.pb.txt", name="toy")
    D = d.dbu_per_micron
    assert d.name == "toy"
    assert (d.core.width, d.core.height) == (100 * D, 80 * D)
    assert [m.name for m in d.macros] == ["M0"]
    m = d.macros[0]
    # CT gives the centre; Design stores the lower-left corner
    assert (m.x, m.y, m.width, m.height) == (20 * D, 25 * D, 20 * D, 10 * D)
    # CT pin offsets are from the centre; Design pins are from the lower-left
    assert m.pins["A"] == pytest.approx((5 * D, 7 * D))
    assert m.pins["Z"] == pytest.approx((20 * D, 5 * D))
    assert len(d.cells) == 1 and d.cells[0].is_cluster
    assert [p.name for p in d.ports] == ["P0"] and (d.ports[0].x, d.ports[0].y) == (0.0, 40.0 * D)
    nets = sorted(d.nets, key=lambda n: n.name)
    assert [n.name for n in nets] == ["n_M0/Z", "n_P0"]
    z = nets[0]
    assert z.weight == 2.0
    assert [(p.node, p.pin, p.is_port) for p in z.pins] == [("M0", "Z", False), ("G0", "I", False), ("P0", "", True)]
    assert (d.hroutes_per_micron, d.vroutes_per_micron) == (11.5, 12.5)
    # snap grid well below one 32x32 bin and rows cover the core
    assert d.site_width * 32 < d.core.width and d.row_height * 32 < d.core.height
    arr = d.arrays()
    assert arr.n_macros == 1 and arr.n_cells == 1 and arr.n_ports == 1
    assert np.isfinite(arr.pin_dx).all()
