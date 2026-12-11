"""Classical baselines on the scale-up held-out designs, scored with the training reward.

    python -m macromind.place.scale_baselines --data data/ct --split data/split.json --seeds 0 1 --out baselines.json

For each design: the greedy wire-mask placer (deterministic) and simulated annealing (``--sa-budget`` proxy
evaluations per seed). Each placement is scored like an RL episode: cluster pass, proxy, then
reward = (ref - cost) / ref with the trainer's per-design reference. SA needs a legal start (grid packing);
designs where grid packing fails (dense Ariane variants) start SA from the wire-mask placement instead.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def _one(args):
    path, ref, method, seed, budget = args
    from ..legalize.legalizer import LegalizationError
    from .env import EnvConfig, terminal_cost
    from .evaluate import wiremask_place
    from .multitrain import load_design

    d = load_design(path)
    cfg = EnvConfig()
    t0 = time.perf_counter()
    note = ""
    if method == "wiremask":
        p = wiremask_place(d, cfg, reference=1.0)
    else:
        from ..baselines.placers import SAConfig, sa_place

        try:
            p = sa_place(d, seed=seed, budget=budget)
        except LegalizationError:
            start = wiremask_place(d, cfg, reference=1.0)
            d2 = d.apply_placement(start)
            p = sa_place(d2, seed=seed, budget=budget, config=SAConfig(init="current"))
            note = "start=wiremask"
    cost = terminal_cost(d, p, cfg)[1]
    return {"design": d.name, "method": method, "seed": seed, "reward": (ref - cost) / ref, "cost": cost,
            "s": time.perf_counter() - t0, "note": note}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m macromind.place.scale_baselines", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--sa-budget", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    data = Path(a.data)
    refs = json.loads((data / "references_g32.json").read_text())
    names = json.loads(Path(a.split).read_text())["test"]
    jobs = [(str(data / f"{n}.pkl.gz"), refs[n], "wiremask", 0, 0) for n in names]
    jobs += [(str(data / f"{n}.pkl.gz"), refs[n], "sa", s, a.sa_budget) for n in names for s in a.seeds]
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(_one, jobs):
            print(json.dumps(r), flush=True)
            out.append(r)
    Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
