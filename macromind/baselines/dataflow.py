"""Dataflow-aware macro placer: hierarchy-grouped blocks on the core periphery, then SA refinement.

Accelerators such as NanoXL have a few logical memories (scratchpad, weight, KV, ...) each split
into several identical banks that are read in parallel. Spreading those banks over the core (what
the shelf grid does, and what SA often keeps) cuts the standard-cell area into channels and
lengthens the bank-to-datapath wires. This placer encodes two structural priors that RTLMP-style
hierarchical placers use, and leaves the rest to the proxy cost:

1. **Grouping by hierarchy.** Macros are grouped at the shallowest instance-hierarchy level that
   splits them (``g_buf[0].*`` .. ``g_buf[4].*`` for NanoXL: 5 groups of 8 banks). Each group is
   packed into one compact block (1-2 macros deep), so the banks of one memory stay together.
2. **Periphery.** Blocks sit against the core edges (bottom/top blocks are 1-2 rows deep,
   left/right blocks 1-2 columns wide), leaving one contiguous standard-cell region in the middle.

``budget`` proxy evaluations are split between ranking random block layouts (assignment of groups
to edges, block depth, order and spacing along each edge; about a quarter of the budget) and a
low-temperature simulated annealing pass started from the best layout with small moves, so it can
fix orientation and local positions without dissolving the blocks.
"""

from __future__ import annotations

import dataclasses
import math
import re
import time

import numpy as np

from ..core.design import Design, Placement
from ..cost.proxy import ProxyConfig, proxy_cost
from ..legalize.legalizer import LegalizationError, SnapGrid, legalize

MAX_DEPTH = 0.3


def hierarchy_groups(names: list[str]) -> list[list[int]]:
    """Group instance names at the shallowest hierarchy level that splits them.

    Names are split on ``.`` and ``/`` (backslash escapes ignored). The level is the first depth at
    which the prefixes differ; macros sharing the prefix up to and including that level form a
    group. If every macro would be its own group, or there is only one macro, each macro is a group.
    """
    n = len(names)
    if n <= 1:
        return [[i] for i in range(n)]
    toks = [re.split(r"[./]", s.replace("\\", "")) for s in names]
    depth = min(len(t) for t in toks)
    for d in range(depth):
        keys: dict[tuple, list[int]] = {}
        for i, t in enumerate(toks):
            keys.setdefault(tuple(t[: d + 1]), []).append(i)
        if len(keys) > 1:
            groups = list(keys.values())
            if len(groups) == n:
                break
            return groups
    return [[i] for i in range(n)]


def _block_layout(design: Design, groups: list[list[int]], rng: np.random.Generator, w: np.ndarray,
                  h: np.ndarray) -> Placement:
    """One random periphery layout: each group becomes a block on one edge (unlegalised)."""
    p = design.placement()
    p.orient[:] = 0
    c = design.core
    halo = design.halo
    grid = SnapGrid.of(design)
    def pitch(g):
        # macro pitch inside a block, rounded up to the placement grid so snapping never eats the halo
        mw, mh = float(np.max(w[g])), float(np.max(h[g]))
        return mw, mh, math.ceil((mw + halo) / grid.px) * grid.px, math.ceil((mh + halo) / grid.py) * grid.py

    def length(g, depth, horiz):
        mw, mh, sx, sy = pitch(g)
        n_along = math.ceil(len(g) / depth)
        return (n_along - 1) * (sx if horiz else sy) + (mw if horiz else mh), depth * (sy if horiz else sx)

    # capacity-aware random assignment: each group (in random order) takes a random (edge, depth)
    # among those that still fit; bottom/top depth shrinks the room left for the left/right edges
    edges: dict[str, list[tuple[list[int], int]]] = {"B": [], "T": [], "L": [], "R": []}

    def fits(e: dict) -> bool:
        used = {k: [length(g, d, k in "BT") for g, d in e[k]] for k in e}
        db = max((u[1] for u in used["B"]), default=0.0)
        dt = max((u[1] for u in used["T"]), default=0.0)
        room = {"B": c.width, "T": c.width, "L": c.height - db - dt, "R": c.height - db - dt}
        return all(sum(u[0] for u in used[k]) + halo * max(len(used[k]) - 1, 0) <= room[k] for k in e)

    for _attempt in range(50):  # restart when an early choice leaves no room for a later group
        edges = {"B": [], "T": [], "L": [], "R": []}
        stuck = False
        for gi in rng.permutation(len(groups)):
            g = groups[gi]
            depths = [d for d in (1, 2, 4) if d <= len(g)] or [1]
            # a block may reach at most MAX_DEPTH of the way into the core, so the middle stays open
            opts = [(e, d) for e in "BTLR" for d in depths
                    if d == 1 or length(g, d, e in "BT")[1] <= MAX_DEPTH * (c.height if e in "BT" else c.width)]
            ok = [o for o in opts if fits({k: v + ([(g, o[1])] if k == o[0] else []) for k, v in edges.items()})]
            stuck |= not ok
            e, d = (ok or opts)[rng.integers(len(ok or opts))]
            edges[e].append((g, d))
        if not stuck:
            break

    def pack(edge: str, items, lo: float, hi: float, base: float):
        # lay blocks along the edge from lo to hi with even gaps; return the depth used
        horiz = edge in "BT"
        blocks = []
        for g, depth in items:
            n_along = math.ceil(len(g) / depth)
            blocks.append((g, depth, n_along) + pitch(g) + (length(g, depth, horiz)[0],))
        total = sum(b[-1] for b in blocks) + halo * max(len(blocks) - 1, 0)
        slack = max(0.0, hi - lo - total)
        gap = slack / (len(blocks) - 1) if len(blocks) > 1 else 0.0
        pos = lo if len(blocks) > 1 else lo + slack * rng.random()
        used = 0.0
        for g, depth, n_along, mw, mh, sx, sy, blen in blocks:
            pos = float(grid.up_x(pos) if horiz else grid.up_y(pos))
            if horiz:
                b0 = float(grid.up_y(base)) if edge == "B" else float(grid.down_y(base - mh))
            else:
                b0 = float(grid.up_x(base)) if edge == "L" else float(grid.down_x(base - mw))
            for k, i in enumerate(g):
                a, d = k % n_along, k // n_along
                if horiz:
                    p.x[i], p.y[i] = int(pos + a * sx), int(b0 + d * sy if edge == "B" else b0 - d * sy)
                else:
                    p.y[i], p.x[i] = int(pos + a * sy), int(b0 + d * sx if edge == "L" else b0 - d * sx)
            used = max(used, depth * (sy if horiz else sx))
            pos += blen + halo + gap
        return used

    db = pack("B", edges["B"], c.xl, c.xh, c.yl)
    dt = pack("T", edges["T"], c.xl, c.xh, c.yh)
    pack("L", edges["L"], c.yl + db, c.yh - dt, c.xl)
    pack("R", edges["R"], c.yl + db, c.yh - dt, c.xh)
    return p


def dataflow_place(design: Design, seed: int = 0, budget: int | None = None,
                   proxy: ProxyConfig | None = None) -> Placement:
    """Hierarchy-grouped periphery blocks ranked by the proxy, then a local SA pass (see module doc)."""
    from .placers import SAConfig, _dims, _movable, sa_place

    t0 = time.perf_counter()
    # work inside the core shrunk by one halo: a macro flush with the core edge leaves a sub-pitch
    # channel that pdngen cannot repair (PDN-0179 on the NanoXL floorplan)
    if design.halo > 0:
        g0 = SnapGrid.of(design)  # inset by whole sites/rows so the placement grid is unchanged
        dx = math.ceil(design.halo / g0.px) * g0.px
        dy = math.ceil(design.halo / g0.py) * g0.py
        c0 = design.core
        design = dataclasses.replace(design, core=type(c0)(c0.xl + dx, c0.yl + dy, c0.xh - dx, c0.yh - dy))
    budget = int(budget if budget is not None else 8000)
    cfg = proxy or ProxyConfig()
    rng = np.random.default_rng(seed)
    grid = SnapGrid.of(design)
    mov = _movable(design)
    names = [design.macros[i].name for i in mov]
    groups = [[int(mov[j]) for j in g] for g in hierarchy_groups(names)]
    w, h = _dims(design, np.zeros(design.n_macros, dtype=np.int8))

    n_layouts = max(1, budget // 4)
    best, best_cost, tried, failed = None, math.inf, 0, 0
    for _ in range(n_layouts):
        tried += 1
        raw = _block_layout(design, groups, rng, w, h)
        try:
            cand = legalize(design, raw)
        except LegalizationError:
            failed += 1
            continue
        # a layout whose blocks collide gets torn apart by the legaliser: skip it rather than let the
        # proxy pick a scattered placement
        if np.max(np.abs(cand.x - raw.x) + np.abs(cand.y - raw.y), initial=0) > 2 * design.halo + 4 * grid.py:
            failed += 1
            continue
        cost = proxy_cost(design, cand, cfg).proxy
        if cost < best_cost:
            best, best_cost = cand, cost
    if best is None:  # pathological: fall back to the plain SA start
        from .placers import grid_place

        best = grid_place(design, seed)
        best_cost = proxy_cost(design, best, cfg).proxy

    sa_budget = budget - tried
    layout_cost = best_cost
    if sa_budget > 0 and len(mov):
        # no swaps: exchanging banks of different memories would dissolve the blocks
        sa_cfg = SAConfig(init="current", p_shift=0.5, p_swap=0.0, p_flip=0.5, shift_start=0.01, shift_end=0.002,
                          accept_init=0.2, proxy=cfg)
        out = sa_place(design.apply_placement(best), seed=seed, budget=sa_budget, config=sa_cfg)
        best_cost = float(out.meta.get("best_proxy", best_cost))
    else:
        out = best
    out.meta.update(method="dataflow", seed=seed, groups=len(groups), layouts=tried, layouts_failed=failed,
                    layout_proxy=layout_cost, best_proxy=best_cost, runtime_s=time.perf_counter() - t0)
    return out
