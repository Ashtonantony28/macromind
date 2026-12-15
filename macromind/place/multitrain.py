"""Multi-design PPO training for scaled-up policies (GPU learner + CPU env workers).

The v1 trainer (:mod:`macromind.place.train`) steps every env in the main
process and runs the policy on the CPU, which is fine for the 136k-parameter
policy on 6 synthetic designs but not for 1M-30M parameter policies on dozens
of real netlists. Here:

* **Env workers** (``--workers`` processes) each own the envs of the designs
  assigned to them for one iteration and step them on request. The proxy cost,
  wire mask and RUDY maps stay in numpy, exactly as in v1, so rewards are
  comparable.
* **Learner** (main process, CUDA if available) encodes each design's graph
  once per tick, runs the policy for all designs of the iteration, sends the
  actions, and does the PPO update. While the GPU works on design ``k`` the
  workers are stepping the others.
* **Designs** come from a dataset directory of pickled :class:`Design` files
  (``python -m macromind.data build``) plus optional synthetic designs. Each
  iteration samples ``--designs-per-iter`` training designs.
* **Model size** is a preset (:data:`PRESETS`): S is the v1 architecture, M/L/XL
  only widen and deepen it, so a size sweep changes capacity and nothing else.
* **Checkpoints** every ``--ckpt-minutes`` (default 5) to ``OUT/state.pt``
  (policy, optimiser, RNG, counters); ``--resume`` continues from it. The
  inference checkpoint ``OUT/policy.pt`` has the same format as v1, so
  ``rl_place`` / the ORFS hook can load it.

Example (Colab, L4)::

    python -m macromind.place.multitrain --data data/ct --split data/split.json --size L \\
        --steps 3000000 --designs-per-iter 8 --episodes 16 --workers 8 --out /content/drive/MyDrive/mm/L --resume
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..core.design import Design
from .agent import save_checkpoint
from .env import EnvConfig, PlacementEnv, reference_proxy
from .policy import PolicyConfig, PolicyNet, obs_to_tensors
from .ppo import PPOConfig, ppo_loss

PRESETS: dict[str, dict] = {
    # v1 architecture (0.14 M parameters)
    "S": dict(hidden=64, gnn_layers=3, conv_ch=32, dilations=(1, 2, 4)),
    # 1.2 M
    "M": dict(hidden=128, gnn_layers=5, conv_ch=96, dilations=(1, 2, 4, 8)),
    # 7.8 M
    "L": dict(hidden=256, gnn_layers=6, conv_ch=192, dilations=(1, 2, 4, 8, 1, 2, 4, 8)),
    # 29.7 M
    "XL": dict(hidden=384, gnn_layers=8, conv_ch=320, dilations=(1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8)),
}


def preset_config(size: str, grid: int = 32) -> PolicyConfig:
    return PolicyConfig(grid=grid, **PRESETS[size])


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ dataset
def load_design(path: str | Path) -> Design:
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def load_split(data_dir: str | Path, split: str | Path | None) -> tuple[list[Path], list[Path]]:
    data_dir = Path(data_dir)
    files = {p.name.split(".")[0]: p for p in sorted(data_dir.glob("*.pkl.gz"))}
    if not split:
        return list(files.values()), []
    s = json.loads(Path(split).read_text())
    missing = [n for n in s["train"] + s["test"] if n not in files]
    if missing:
        raise FileNotFoundError(f"designs not in {data_dir}: {missing}")
    return [files[n] for n in s["train"]], [files[n] for n in s["test"]]


# ------------------------------------------------------------------ workers
def _worker(conn, grid: int):
    """Owns envs for the designs it is given. Commands are tuples (cmd, *args)."""
    torch.set_num_threads(1)
    cache: dict[str, tuple[Design, float]] = {}
    envs: dict[str, list[PlacementEnv]] = {}
    cfg = EnvConfig(grid=grid)
    while True:
        msg = conn.recv()
        cmd = msg[0]
        try:
            if cmd == "close":
                conn.send(("ok",))
                return
            if cmd == "load":  # (key, path_or_design, reference or None, n_envs)
                key, src, ref, n = msg[1:]
                dkey = key.split("#")[0]
                if dkey not in cache:
                    d = load_design(src) if isinstance(src, (str, Path)) else src
                    cache[dkey] = (d, float(ref) if ref is not None else reference_proxy(d, cfg))
                d, ref = cache[dkey]
                cur = envs.setdefault(key, [])
                while len(cur) < n:
                    cur.append(PlacementEnv(d, cfg, ref))
                obs = [e.reset() for e in cur[:n]]
                conn.send(("ok", ref, cur[0].n_steps, obs))
            elif cmd == "step":  # (key, actions)
                key, actions = msg[1:]
                out = []
                for e, a in zip(envs[key], actions):
                    if e.done:
                        out.append(None)
                        continue
                    o, r, done, _ = e.step(int(a))
                    out.append((o, r, done))
                conn.send(("ok", out))
            elif cmd == "results":  # (key, n)
                key, n = msg[1:]
                res = []
                for e in envs[key][:n]:
                    p = getattr(e, "final_placement", None)
                    r = e.result
                    res.append({"proxy": None if r is None else float(r.proxy),
                                "terms": None if r is None else {k: float(v) for k, v in asdict(r).items() if isinstance(v, (int, float))},
                                "fallbacks": int(e.fallbacks),
                                "xy": None if p is None else (p.x.tolist(), p.y.tolist())})
                conn.send(("ok", res))
            elif cmd == "drop_prefix":  # free eval envs (and their cached designs)
                for k in [k for k in envs if k.startswith(msg[1])]:
                    envs.pop(k)
                for k in [k for k in cache if (k + "#").startswith(msg[1])]:
                    cache.pop(k)
                conn.send(("ok",))
            else:
                conn.send(("err", f"unknown command {cmd}"))
        except Exception as exc:  # report, keep serving
            import traceback

            conn.send(("err", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))


_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class WorkerPool:
    def __init__(self, n: int, grid: int):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        # One BLAS/OpenMP thread per worker: the envs' small matmuls gain nothing from threads, and N workers x
        # n_cpu BLAS threads each oversubscribe the machine (on a 12-vCPU Colab VM this stalled rollouts ~10x).
        saved = {k: os.environ.get(k) for k in _THREAD_VARS}
        os.environ.update({k: "1" for k in _THREAD_VARS})
        try:
            for _ in range(n):
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(b, grid), daemon=True)
                p.start()
                self.conns.append(a)
                self.procs.append(p)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def call(self, w: int, *msg):
        self.conns[w].send(msg)
        return self.recv(w)

    def send(self, w: int, *msg):
        self.conns[w].send(msg)

    def recv(self, w: int):
        r = self.conns[w].recv()
        if r[0] != "ok":
            raise RuntimeError(f"worker {w}: {r[1]}")
        return r[1:]

    def close(self):
        for c in self.conns:
            try:
                c.send(("close",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)


# ------------------------------------------------------------------ rollout
class Rollout:
    """Per-design rollout in the shape :func:`macromind.place.ppo.ppo_loss` expects."""

    def __init__(self, task, obs, actions, logp, values, adv, returns, rewards, results):
        self.task, self.obs, self.actions, self.logp = task, obs, actions, logp
        self.values, self.adv, self.returns, self.rewards, self.results = values, adv, returns, rewards, results


class _Task:
    def __init__(self, key: str, graph):
        self.key, self.graph = key, graph


def _to(tens: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in tens.items()}


def _plan_chunks(jobs, T_of: dict, n: int, W: int, max_chunks: int | None = None):
    """Split each design's ``n`` episodes into chunks and assign chunks to workers, longest first, least-loaded
    worker first (load = episodes x steps), so one slow design does not serialise the iteration."""
    max_chunks = max_chunks or max(2, -(-2 * W // max(1, len(jobs))))
    chunks = []
    for key, src, ref in jobs:
        c = max(1, min(n, max_chunks))
        sizes = [n // c + (1 if i < n % c else 0) for i in range(c)]
        off = 0
        for i, m in enumerate(sizes):
            chunks.append({"key": key, "src": src, "ref": ref, "ck": f"{key}#{i}", "n": m, "off": off})
            off += m
    load = [0.0] * W
    for ch in sorted(chunks, key=lambda c: -c["n"] * T_of.get(c["key"], 100)):
        w = int(np.argmin(load))
        ch["w"] = w
        load[w] += ch["n"] * T_of.get(ch["key"], 100)
    return chunks


@torch.no_grad()
def parallel_rollout(policy: PolicyNet, pool: WorkerPool, jobs: list[tuple[str, object, float | None]], graphs: dict,
                     n: int, device, *, greedy: bool = False, ppo: PPOConfig | None = None, keep_obs: bool = True,
                     T_of: dict | None = None) -> list[Rollout]:
    """Run ``n`` episodes for each ``(key, source, reference)`` in ``jobs``.

    Episodes are split into chunks spread over the workers (:func:`_plan_chunks`). Each tick the learner runs one
    batched forward pass per design over all of that design's chunks (the graph is encoded once per design per
    rollout) and sends every chunk its actions, so workers step while the GPU handles the next design.
    """
    ppo = ppo or PPOConfig()
    W = len(pool.conns)
    chunks = _plan_chunks(jobs, T_of or {}, n, W)
    for ch in chunks:
        pool.send(ch["w"], "load", ch["ck"], ch["src"], ch["ref"], ch["n"])
    state = {key: {"key": key, "chunks": [], "obs": [None] * n, "t": 0, "store": [], "acts": [], "lps": [], "vals": [],
                   "rewards": np.zeros(n), "enc": policy.encode(graphs[key].to(device))} for key, _, _ in jobs}
    for ch in chunks:
        ref, T, obs = pool.recv(ch["w"])
        s = state[ch["key"]]
        s["T"], s["ref"] = T, ref
        s["chunks"].append(ch)
        s["obs"][ch["off"]: ch["off"] + ch["n"]] = obs
    active = [s for s in state.values() if s["T"] > 0]
    while active:
        for s in active:
            tens = obs_to_tensors(s["obs"])
            logits, v = policy(s["enc"], **_to(tens, device))
            logits = logits.float()
            a = logits.argmax(-1) if greedy else torch.multinomial(torch.softmax(logits, -1), 1).squeeze(-1)
            lp = torch.log_softmax(logits, -1).gather(1, a[:, None]).squeeze(-1)
            if keep_obs:
                tens["image"] = tens["image"].half()
                s["store"].append(tens)
            al = a.tolist()
            s["acts"].append(a.cpu())
            s["lps"].append(lp.cpu())
            s["vals"].append(v.float().cpu())
            for ch in s["chunks"]:
                pool.send(ch["w"], "step", ch["ck"], al[ch["off"]: ch["off"] + ch["n"]])
        for s in active:
            for ch in s["chunks"]:
                (out,) = pool.recv(ch["w"])
                for k, o in enumerate(out):
                    j = ch["off"] + k
                    s["obs"][j] = o[0]
                    if o[2]:
                        s["rewards"][j] = o[1]
            s["t"] += 1
        active = [s for s in active if s["t"] < s["T"]]
    rolls = []
    for key, _, _ in jobs:
        s = state[key]
        res = []
        for ch in s["chunks"]:
            res += pool.call(ch["w"], "results", ch["ck"], ch["n"])[0]
        T = s["T"]
        V = torch.stack(s["vals"]) if T else torch.zeros(0, n)
        R = torch.zeros(T, n)
        if T:
            R[-1] = torch.as_tensor(s["rewards"], dtype=torch.float32)
        adv = torch.zeros(T, n)
        last = torch.zeros(n)
        for t in reversed(range(T)):
            nv = V[t + 1] if t + 1 < T else torch.zeros(n)
            delta = R[t] + ppo.gamma * nv - V[t]
            last = delta + ppo.gamma * ppo.lam * last
            adv[t] = last
        obs_cat = {k: torch.cat([st[k] for st in s["store"]]) for k in s["store"][0]} if (keep_obs and s["store"]) else {}
        rolls.append(Rollout(_Task(key, graphs[key]), obs_cat, torch.cat(s["acts"]) if T else torch.zeros(0, dtype=torch.long),
                             torch.cat(s["lps"]) if T else torch.zeros(0), V.reshape(-1), adv.reshape(-1), (adv + V).reshape(-1),
                             s["rewards"], res))
    return rolls


def ppo_update_device(policy: PolicyNet, opt, rolls: list[Rollout], cfg: PPOConfig, device, scaler=None, amp: bool = False) -> dict:
    """PPO update with minibatches moved to ``device``; one design per minibatch (its graph is encoded once)."""
    stats: dict[str, list] = {}
    graphs = {ro.task.key: ro.task.graph.to(device) for ro in rolls}
    batches = []
    for ro in rolls:
        a = ro.adv
        adv = (a - a.mean()) / (a.std() + 1e-8) if len(a) > 1 else a
        N = len(ro.actions)
        for _ in range(cfg.epochs):
            perm = torch.randperm(N)
            batches += [(ro, adv, perm[s: s + cfg.minibatch]) for s in range(0, N, cfg.minibatch)]
    random.shuffle(batches)
    for ro, adv, idx in batches:
        sub = _SubRollout(ro, idx, adv, graphs[ro.task.key], device)
        ar = torch.arange(len(idx), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss, st = ppo_loss(policy, sub, ar, cfg, sub.adv)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
        opt.step()
        st["loss"] = loss.item()
        st["grad_norm"] = float(gn)
        for k, v in st.items():
            stats.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in stats.items()}


class _SubRollout:
    def __init__(self, ro: Rollout, idx, adv, graph, device):
        self.task = _Task(ro.task.key, graph)
        self.obs = {k: (v[idx].float() if k == "image" else v[idx]).to(device, non_blocking=True) for k, v in ro.obs.items()}
        self.actions = ro.actions[idx].to(device)
        self.logp = ro.logp[idx].to(device)
        self.returns = ro.returns[idx].to(device)
        self.adv = adv[idx].to(device)


# ------------------------------------------------------------------ evaluation
def evaluate(policy: PolicyNet, pool: WorkerPool, test: list[Path], graphs: dict, refs: dict, device, k: int = 16, seed: int = 0,
             T_of: dict | None = None) -> dict:
    """Greedy and best-of-``k`` proxy on each test design (reward = (grid_ref - proxy) / grid_ref)."""
    policy.eval()
    jobs = [(p.name.split(".")[0], str(p), refs.get(p.name.split(".")[0])) for p in test]
    out = {}
    g = parallel_rollout(policy, pool, jobs, graphs, 1, device, greedy=True, keep_obs=False, T_of=T_of)
    torch.manual_seed(seed)
    s = parallel_rollout(policy, pool, jobs, graphs, k, device, keep_obs=False, T_of=T_of) if k else [None] * len(jobs)
    for (key, _, _), gr, sr in zip(jobs, g, s):
        rec = {"greedy_reward": float(gr.rewards[0]), "greedy_proxy": gr.results[0]["proxy"]}
        if sr is not None:
            px = [r["proxy"] for r in sr.results if r["proxy"] is not None]
            rec.update(best_reward=float(sr.rewards.max()), mean_reward=float(sr.rewards.mean()), best_proxy=min(px) if px else None,
                       distinct=len({(tuple(r["xy"][0]), tuple(r["xy"][1])) for r in sr.results if r["xy"]}))
        out[key] = rec
    for w in range(len(pool.conns)):
        pool.call(w, "drop_prefix", tuple(key + "#" for key, _, _ in jobs))
    policy.train()
    return out


# ------------------------------------------------------------------ main loop
def _rng_state():
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s):
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def build_graphs(paths: list[Path], workers: int = 4) -> dict:
    from ..graph.tensors import build_graph

    out = {}
    for p in paths:
        out[p.name.split(".")[0]] = build_graph(load_design(p))
    return out


def compute_references(paths: list[Path], grid: int, workers: int) -> dict:
    """Grid-packing reference proxy per design (deterministic), computed in parallel and cached next to the data."""
    from concurrent.futures import ProcessPoolExecutor

    cache = paths[0].parent / f"references_g{grid}.json" if paths else None
    refs = json.loads(cache.read_text()) if cache and cache.exists() else {}
    todo = [p for p in paths if p.name.split(".")[0] not in refs]
    if todo:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            for p, r in zip(todo, ex.map(_ref_one, [(str(p), grid) for p in todo])):
                refs[p.name.split(".")[0]] = r
        try:
            cache.write_text(json.dumps(refs, indent=1, sort_keys=True))
        except OSError:
            pass
    return refs


def _ref_one(args):
    """Grid-packing reference (as in v1); designs too dense for shelf packing (Ariane: ~50% macro area) fall back to
    the greedy wire-mask placement, which always legalises."""
    from ..legalize.legalizer import LegalizationError
    from .env import terminal_cost
    from .evaluate import wiremask_place

    p, grid = args
    d = load_design(p)
    cfg = EnvConfig(grid=grid)
    try:
        return float(reference_proxy(d, cfg))
    except LegalizationError:
        return float(terminal_cost(d, wiremask_place(d, cfg, reference=1.0), cfg)[1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m macromind.place.multitrain", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory of <name>.pkl.gz designs")
    ap.add_argument("--split", default=None, help="JSON {train: [...], test: [...]}")
    ap.add_argument("--size", choices=sorted(PRESETS), default="S")
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1_000_000, help="total env steps (macro placements)")
    ap.add_argument("--time-limit", type=float, default=None, help="hours for this invocation")
    ap.add_argument("--max-wall", type=float, default=None, help="hours of training wall time in total (across resumes)")
    ap.add_argument("--designs-per-iter", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=25, help="iterations")
    ap.add_argument("--eval-k", type=int, default=16)
    ap.add_argument("--ckpt-minutes", type=float, default=5.0)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast in the PPO update (CUDA)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run: 2 designs, S, 2 iterations")
    a = ap.parse_args(argv)
    if a.smoke:
        a.steps, a.designs_per_iter, a.episodes, a.workers, a.eval_every, a.eval_k, a.epochs = 1, 2, 2, 2, 1, 2, 1

    device = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train_p, test_p = load_split(a.data, a.split)
    if a.smoke:
        train_p, test_p = train_p[:2], (test_p or train_p)[:1]
    t0 = time.perf_counter()
    refs = compute_references(train_p + test_p, a.grid, max(1, a.workers))
    graphs = build_graphs(train_p + test_p)
    T_of = {k: g.n_macros for k, g in graphs.items()}
    print(f"{len(train_p)} train / {len(test_p)} test designs, references+graphs in {time.perf_counter() - t0:.0f}s", flush=True)

    policy = PolicyNet(preset_config(a.size, a.grid)).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=a.lr)
    ppo = PPOConfig(lr=a.lr, episodes_per_batch=a.episodes, ent_coef=a.ent, epochs=a.epochs, minibatch=a.minibatch)
    env_cfg = EnvConfig(grid=a.grid)
    it, steps, wall = 0, 0, 0.0
    best_eval = -float("inf")
    state_path = out / "state.pt"
    if a.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        policy.load_state_dict(st["policy"])
        opt.load_state_dict(st["opt"])
        it, steps, wall, best_eval = st["iter"], st["steps"], st["wall"], st.get("best_eval", best_eval)
        _set_rng_state(st["rng"])
        print(f"resumed at iter {it}, {steps} steps, {wall / 3600:.2f} h", flush=True)
    meta = {"size": a.size, "params": n_params(policy), "train": [p.name.split(".")[0] for p in train_p],
            "test": [p.name.split(".")[0] for p in test_p], "ppo": ppo.as_dict(), "args": vars(a),
            "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"size {a.size}: {meta['params'] / 1e6:.2f} M parameters on {device} ({meta['gpu']})", flush=True)

    pool = WorkerPool(a.workers, a.grid)
    logf = open(out / "log.jsonl", "a")
    last_ckpt = time.perf_counter()
    start = time.perf_counter()
    wall0 = wall

    def save_state():
        tmp = state_path.with_suffix(".tmp")
        torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "iter": it, "steps": steps,
                    "wall": wall, "best_eval": best_eval, "rng": _rng_state()}, tmp)
        os.replace(tmp, state_path)
        save_checkpoint(out / "policy.pt", policy.to("cpu"), env_cfg, {"meta": meta, "steps": steps, "iter": it,
                                                                       "inference": {"k": 64, "include_greedy": True, "select": "proxy"}})
        policy.to(device)

    def run_eval():
        nonlocal best_eval
        if not test_p:
            return
        te = time.perf_counter()
        ev = evaluate(policy, pool, test_p, graphs, refs, device, k=a.eval_k, seed=a.seed, T_of=T_of)
        score = float(np.mean([r.get("best_reward", r["greedy_reward"]) for r in ev.values()]))
        rec = {"eval_iter": it, "steps": steps, "wall": wall, "mean_best_reward": score,
               "mean_greedy_reward": float(np.mean([r["greedy_reward"] for r in ev.values()])), "designs": ev,
               "eval_s": time.perf_counter() - te}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(f"  eval it {it}: mean best-of-{a.eval_k} reward {score:+.4f}, greedy {rec['mean_greedy_reward']:+.4f} ({rec['eval_s']:.0f}s)", flush=True)
        if score > best_eval:
            best_eval = score
            save_checkpoint(out / "policy_best.pt", policy.to("cpu"), env_cfg, {"meta": meta, "steps": steps, "iter": it, "eval": score,
                                                                               "inference": {"k": 64, "include_greedy": True, "select": "proxy"}})
            policy.to(device)

    try:
        if it == 0:
            run_eval()
        while steps < a.steps:
            if a.time_limit and time.perf_counter() - start > a.time_limit * 3600:
                print("time limit reached", flush=True)
                break
            if a.max_wall and wall0 + time.perf_counter() - start > a.max_wall * 3600:
                print(f"max wall {a.max_wall} h reached at {steps} steps", flush=True)
                (out / "WALL_CAPPED").write_text(json.dumps({"iter": it, "steps": steps}))
                break
            it += 1
            ti = time.perf_counter()
            use_amp = a.amp and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8  # bf16 needs Ampere+ (T4 falls back to fp32)
            batch = random.sample(train_p, min(a.designs_per_iter, len(train_p)))
            jobs = [(p.name.split(".")[0], str(p), refs.get(p.name.split(".")[0])) for p in batch]
            policy.eval()
            rolls = parallel_rollout(policy, pool, jobs, graphs, a.episodes, device, ppo=ppo, T_of=T_of)
            tr = time.perf_counter() - ti
            policy.train()
            stats = ppo_update_device(policy, opt, rolls, ppo, device, amp=use_amp)
            n_steps = int(sum(len(r.actions) for r in rolls))
            steps += n_steps
            wall = wall0 + time.perf_counter() - start
            rec = {"iter": it, "steps": steps, "wall": wall, "rollout_s": tr, "update_s": time.perf_counter() - ti - tr,
                   "reward": float(np.mean([r.rewards.mean() for r in rolls])),
                   "designs": {r.task.key: float(r.rewards.mean()) for r in rolls}, **stats}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"it {it:4d} steps {steps:8d} wall {wall / 3600:5.2f}h roll {tr:5.0f}s upd {rec['update_s']:4.0f}s "
                  f"reward {rec['reward']:+.4f} ent {stats['entropy']:.3f} kl {stats['kl']:+.4f}", flush=True)
            del rolls
            if a.eval_every and it % a.eval_every == 0:
                run_eval()
            if time.perf_counter() - last_ckpt > a.ckpt_minutes * 60:
                save_state()
                last_ckpt = time.perf_counter()
        if not (a.eval_every and it % a.eval_every == 0):
            run_eval()
        save_state()
        capped = (out / "WALL_CAPPED").exists()
        (out / "DONE" if (steps >= a.steps or capped) else out / "PAUSED").write_text(json.dumps({"iter": it, "steps": steps, "wall": wall}))
    finally:
        logf.close()
        pool.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
