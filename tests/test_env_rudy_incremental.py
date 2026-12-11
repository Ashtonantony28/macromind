"""The env's incremental RUDY map equals a from-scratch RUDY over placed pins after every step."""

import numpy as np

from macromind.core.synthetic import generate_synthetic
from macromind.cost.congestion import rudy_maps
from macromind.place.env import EnvConfig, PlacementEnv


def test_incremental_rudy_matches_full():
    d = generate_synthetic(14, 140, seed=3)
    env = PlacementEnv(d, EnvConfig(grid=16), 1.0)
    obs = env.reset()
    rng = np.random.default_rng(0)
    done = False
    while not done:
        a = int(rng.choice(np.flatnonzero(obs["mask"])))
        obs, _, done, _ = env.step(a)
        x0, x1, y0, y1, cnt = env._net_boxes()
        k = cnt >= 2
        h, v = rudy_maps(x0[k], x1[k], y0[k], y1[k], env.arr.net_weight[k], env.grid)
        full = (0.5 * (h / env.h_cap + v / env.v_cap)).T
        # tolerance: float64 summation-order differences only
        np.testing.assert_allclose(env._rudy(), full, rtol=1e-9, atol=1e-12 * full.max())
