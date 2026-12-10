#!/usr/bin/env python3
"""Collect the NanoXL (sky130hd/nanoxl_asic40) placer comparison from harness job directories.

Reads each job's ppa.json (proxy, placement), the CTS-stage metrics (timing, power, area) and the
global-route log (wirelength, overflow; the GRT stage itself ends in an error because the incremental
reroute after the main pass has no -allow_congestion), and prints a Markdown table. With --plot PNG it
also draws the five macro placements side by side.

    python scripts/nanoxl_results.py [--jobs runs/harness/jobs/sky130hd_nanoxl_asic40] [--plot out.png]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ORDER = ["macromind-grid", "rtlmp", "macromind-sa", "rl-v2-proxy", "macromind-dataflow"]
LABEL = {"macromind-grid": "MacroMind grid", "rtlmp": "RTLMP (ORFS default)", "macromind-sa": "MacroMind SA",
         "rl-v2-proxy": "MacroMind RL (fine-tuned)", "macromind-dataflow": "MacroMind dataflow (new)"}


def collect(jobs: Path) -> dict[str, dict]:
    out = {}
    for d in sorted(jobs.iterdir()):
        name = re.sub(r"-s\d+-grt-[0-9a-f]+$", "", d.name)
        pj, base = d / "ppa.json", d / "logs/sky130hd/nanoxl_asic40/base"
        if name not in ORDER or not pj.exists():
            continue
        rec = json.loads(pj.read_text())
        row = {"proxy": (rec.get("placement") or {}).get("proxy"), "macros": (rec.get("placement") or {}).get("macros", [])}
        cts = base / "4_1_cts.json"
        if cts.exists():
            m = json.loads(cts.read_text())
            row.update(wns=m.get("cts__timing__setup__ws"), power=m.get("cts__power__total"),
                       area=m.get("cts__design__instance__area"))
        log = base / "5_1_grt.log"
        if log.exists():
            t = log.read_text()
            wl = re.search(r"GRT-0018\] Total wirelength: (\d+) um", t)
            ov = re.search(r"^Total\s+\d+\s+\d+\s+([\d.]+)%\s+\d+ / \d+ / (\d+)", t, re.M)
            row.update(grt_wl=int(wl.group(1)) if wl else None,
                       usage=float(ov.group(1)) if ov else None, overflow=int(ov.group(2)) if ov else None)
        out[name] = row
    return out


def table(rows: dict[str, dict]) -> str:
    ref = rows.get("macromind-grid", {}).get("grt_wl")
    lines = ["| Placer | GRT wirelength (m) | vs grid | GRT overflow | routing usage | post-CTS WNS (ns) | fmax (MHz) | power (W) | proxy |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        r = rows.get(k)
        if not r or r.get("grt_wl") is None:
            continue
        rel = f"{100 * (r['grt_wl'] / ref - 1):+.1f}%" if ref else "-"
        fmax = 1000.0 / (20.0 - min(r["wns"], 0.0)) if r.get("wns") is not None else None
        lines.append(f"| {LABEL[k]} | {r['grt_wl'] / 1e6:.1f} | {rel} | {r['overflow'] / 1e6:.2f} M | {r['usage']:.1f}% | "
                     f"{r['wns']:.2f} | {fmax:.1f} | {r['power']:.2f} | {r['proxy']:.3f} |")
    return "\n".join(lines)


def plot(rows: dict[str, dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ks = [k for k in ORDER if k in rows and rows[k]["macros"]]
    fig, axes = plt.subplots(1, len(ks), figsize=(3.2 * len(ks), 3.4))
    for ax, k in zip(axes if len(ks) > 1 else [axes], ks):
        ax.add_patch(Rectangle((20, 20), 9160, 9160, fill=False, lw=0.8))
        for m in rows[k]["macros"]:
            b = int(re.search(r"g_buf\\?\[(\d)", m["name"]).group(1))
            ax.add_patch(Rectangle((m["x"], m["y"]), 1141.72, 632.475, color=f"C{b}", alpha=0.75, lw=0))
        r = rows[k]
        ax.set_title(f"{LABEL[k]}\nGRT WL {r.get('grt_wl', 0) / 1e6:.1f} m", fontsize=8)
        ax.set_xlim(0, 9200), ax.set_ylim(0, 9200), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("NanoXL asic40 macro placements (colour = buffer g_buf[0..4], 8 banks each)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", default="runs/harness/jobs/sky130hd_nanoxl_asic40")
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    rows = collect(Path(a.jobs))
    print(table(rows))
    if a.plot:
        plot(rows, a.plot)
