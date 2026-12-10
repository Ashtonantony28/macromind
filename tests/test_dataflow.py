"""Dataflow placer: hierarchy grouping and block-on-periphery structure."""

import numpy as np
import pytest

from macromind.baselines.dataflow import dataflow_place, hierarchy_groups
from macromind.baselines.placers import _dims
from macromind.core import generate_synthetic
from macromind.legalize import check_legality


def test_hierarchy_groups_nanoxl_names():
    names = [f"g_buf\\[{b}\\].u_buf.g_bank\\[{k}\\].u_bank.g_macro.g_row\\[0\\].g_col\\[0\\].g_m128.u_ram"
             for b in range(5) for k in range(8)]
    groups = hierarchy_groups(names)
    assert sorted(len(g) for g in groups) == [8] * 5
    for g in groups:
        assert len({names[i].split(".")[0] for i in g}) == 1


def test_hierarchy_groups_degenerate():
    assert hierarchy_groups([]) == []
    assert hierarchy_groups(["a/ram"]) == [[0]]
    assert hierarchy_groups(["u0", "u1", "u2"]) == [[0], [1], [2]]  # all distinct -> singletons
    # shared top level, split one level down
    assert sorted(map(len, hierarchy_groups(["top/a/r0", "top/a/r1", "top/b/r0"]))) == [1, 2]


@pytest.fixture(scope="module")
def banked():
    d = generate_synthetic(16, 200, 16, seed=5, macro_area_fraction=0.25)
    side = int(np.sqrt(np.mean([m.width * m.height for m in d.macros])))
    for i, m in enumerate(d.macros):  # 4 memories x 4 identical banks (like SRAM macros)
        m.name = f"mem{i // 4}/bank{i % 4}/ram"
        m.width, m.height = 2 * side, side
    d.touch()
    return d


def test_blocks_stay_together_on_the_edge(banked):
    p = dataflow_place(banked, seed=0, budget=400)
    assert check_legality(banked, p) == []
    assert p.meta["method"] == "dataflow" and p.meta["groups"] == 4
    assert p.meta["layouts"] > p.meta["layouts_failed"]  # at least one intact block layout was found
    w, h = _dims(banked, p.orient)
    c = banked.core
    span = max(c.width, c.height)
    for g in hierarchy_groups([m.name for m in banked.macros]):
        x0, y0 = p.x[g].min(), p.y[g].min()
        x1, y1 = (p.x[g] + w[g]).max(), (p.y[g] + h[g]).max()
        # compact: the block's bounding box is at most 2.5x the banks' own area (halo + SA jitter)
        assert (x1 - x0) * (y1 - y0) <= 2.5 * float((w[g] * h[g]).sum())
        # on the periphery: within 5% of the core size of some edge
        gap = min(x0 - c.xl, c.xh - x1, y0 - c.yl, c.yh - y1)
        assert gap <= 0.05 * span


def test_deterministic(banked):
    a = dataflow_place(banked, seed=2, budget=200)
    b = dataflow_place(banked, seed=2, budget=200)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y) and np.array_equal(a.orient, b.orient)
