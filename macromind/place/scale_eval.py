"""Evaluate trained policies (any size) on held-out designs: greedy + best-of-k proxy, several sampling seeds.

    python -m macromind.place.scale_eval --data data/ct --split data/split.json \\
        --ckpt S=runs/S/policy.pt --ckpt L=runs/L/policy.pt --k 64 --seeds 0 1 2 --out eval.json

Reward = (grid_ref - proxy) / grid_ref, the training reward (higher is better); the reference is the same per-design
reference the trainer used (``references_g<grid>.json`` in the data directory).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .agent import load_checkpoint
from .multitrain import (
    WorkerPool,
    build_graphs,
    compute_references,
    load_split,
    n_params,
    parallel_rollout,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m macromind.place.scale_eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="NAME=path/to/policy.pt (repeatable)")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--which", choices=["test", "train", "all"], default="test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    train_p, test_p = load_split(a.data, a.split)
    paths = {"test": test_p, "train": train_p, "all": train_p + test_p}[a.which]
    pol0, env0, _ = load_checkpoint(a.ckpt[0].split("=", 1)[1])
    refs = compute_references(train_p + test_p, env0.grid, a.workers)
    graphs = build_graphs(paths)
    T_of = {k: g.n_macros for k, g in graphs.items()}
    pool = WorkerPool(a.workers, env0.grid)
    out_path = Path(a.out)
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    try:
        for spec in a.ckpt:
            name, path = spec.split("=", 1)
            policy, env_cfg, ck = load_checkpoint(path)
            policy.to(device).eval()
            rec = res.setdefault(name, {"ckpt": path, "params": n_params(policy), "steps": ck.get("steps"), "designs": {}})
            jobs = [(p.name.split(".")[0], str(p), refs[p.name.split(".")[0]]) for p in paths]
            for todo in ([j] for j in jobs if j[0] not in rec["designs"]):  # one design at a time: resumable
                t0 = time.perf_counter()
                greedy = parallel_rollout(policy, pool, todo, graphs, 1, device, greedy=True, keep_obs=False, T_of=T_of)
                per = {j[0]: {"greedy": float(g.rewards[0]), "best": [], "mean": [], "distinct": []} for j, g in zip(todo, greedy)}
                for sd in a.seeds:
                    torch.manual_seed(sd)
                    for j, r in zip(todo, parallel_rollout(policy, pool, todo, graphs, a.k, device, keep_obs=False, T_of=T_of)):
                        per[j[0]]["best"].append(float(r.rewards.max()))
                        per[j[0]]["mean"].append(float(r.rewards.mean()))
                        per[j[0]]["distinct"].append(len({(tuple(x["xy"][0]), tuple(x["xy"][1])) for x in r.results if x["xy"]}))
                rec["designs"].update(per)
                rec["eval_s"] = rec.get("eval_s", 0) + time.perf_counter() - t0
                rec["mean_best"] = float(np.mean([np.mean(v["best"]) for v in rec["designs"].values()]))
                rec["mean_greedy"] = float(np.mean([v["greedy"] for v in rec["designs"].values()]))
                out_path.write_text(json.dumps(res, indent=1))
                print(f"{name}: {rec['params'] / 1e6:.2f} M params, mean best-of-{a.k} {rec['mean_best']:+.4f}, "
                      f"greedy {rec['mean_greedy']:+.4f} ({rec['eval_s']:.0f}s)", flush=True)
    finally:
        pool.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
