#!/usr/bin/env python3
"""Write a lighter LEF for an OpenRAM sky130 macro: same MACRO header, SIZE and PINs (byte for byte), and
the same OBS area per layer, but re-fractured into far fewer rectangles.

Why: sky130_sram_1rw1r_128x256_8.lef lists 1.78 M OBS rectangles (GDS polygons fractured into tiny
pieces). OpenROAD's pdngen expands them per instance, ~1 GB each, so 40 macros were OOM-killed on the
15 GB container. The union of the rectangles on each layer is exactly preserved: rectangles are
painted on the grid formed by their own edge coordinates (no snapping, no gap closing), then the
covered cells are re-cut into maximal horizontal runs merged vertically. `--check` re-paints the
output and compares it cell by cell with the input.

    python3 designs/nanoxl/make_abstract_lef.py IN.lef OUT.lef [--check]
"""
import re
import sys

import numpy as np

RECT = re.compile(r"\s*RECT\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*;")


def parse_obs(lines):
    layers, cur = {}, None
    for line in lines:
        m = re.match(r"\s*LAYER\s+(\S+)", line)
        if m:
            cur = m.group(1)
            layers.setdefault(cur, [])
            continue
        m = RECT.match(line)
        if m:
            layers[cur].append([round(float(v) * 1000) for v in m.groups()])
    return {k: np.array(v, dtype=np.int64).reshape(-1, 4) for k, v in layers.items()}


def paint(r, xs, ys):
    """Coverage of rectangles r on the grid cells between consecutive xs / ys."""
    x0, x1 = np.searchsorted(xs, r[:, 0]), np.searchsorted(xs, r[:, 2])
    y0, y1 = np.searchsorted(ys, r[:, 1]), np.searchsorted(ys, r[:, 3])
    d = np.zeros((len(ys), len(xs)), dtype=np.int32)
    np.add.at(d, (y0, x0), 1)
    np.add.at(d, (y0, x1), -1)
    np.add.at(d, (y1, x0), -1)
    np.add.at(d, (y1, x1), 1)
    return d.cumsum(0).cumsum(1)[:-1, :-1] > 0


def refracture(cov, xs, ys):
    out, open_runs = [], {}
    for j in range(cov.shape[0] + 1):
        runs = set()
        if j < cov.shape[0]:
            row = np.concatenate([[False], cov[j], [False]])
            e = np.flatnonzero(row[1:] != row[:-1])
            runs = set(zip(e[0::2], e[1::2]))
        for k in list(open_runs):
            if k not in runs:
                out.append((xs[k[0]], ys[open_runs.pop(k)], xs[k[1]], ys[j]))
        for k in runs:
            open_runs.setdefault(k, j)
    return out


def main():
    src, dst, *opt = sys.argv[1:]
    lines = open(src).read().split("\n")
    i0 = next(i for i, l in enumerate(lines) if l.strip() == "OBS")
    i1 = next(i for i in range(i0 + 1, len(lines)) if lines[i].strip() == "END")
    layers = parse_obs(lines[i0 + 1:i1])
    body = ["   OBS"]
    for ln, r in layers.items():
        xs = np.unique(np.concatenate([r[:, 0], r[:, 2]]))
        ys = np.unique(np.concatenate([r[:, 1], r[:, 3]]))
        cov = paint(r, xs, ys)
        rects = refracture(cov, xs, ys)
        if "--check" in opt:
            assert (paint(np.array(rects, dtype=np.int64), xs, ys) == cov).all(), ln
        print(f"{ln}: {len(r)} -> {len(rects)} rectangles", file=sys.stderr)
        body.append(f"      LAYER  {ln} ;")
        body += [f"         RECT  {a / 1000:.3f} {b / 1000:.3f} {c / 1000:.3f} {d / 1000:.3f} ;" for a, b, c, d in rects]
    body.append("   END")
    open(dst, "w").write("\n".join(lines[:i0] + body + lines[i1 + 1:]))


if __name__ == "__main__":
    main()
