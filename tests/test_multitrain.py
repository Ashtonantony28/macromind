"""Scaled-policy presets and an end-to-end CPU smoke run of the multi-design trainer."""

import json

import pytest
import torch

from macromind.place.multitrain import (
    PRESETS,
    _plan_chunks,
    main,
    n_params,
    preset_config,
)
from macromind.place.policy import PolicyConfig, PolicyNet


def test_preset_S_is_v1_architecture():
    assert PolicyNet(preset_config("S")).cfg.as_dict() == PolicyConfig().as_dict()


def test_presets_grow():
    sizes = [n_params(PolicyNet(preset_config(s))) for s in ("S", "M", "L", "XL")]
    assert sizes == sorted(sizes) and sizes[-1] > 100 * sizes[0]
    assert set(PRESETS) == {"S", "M", "L", "XL"}


def test_plan_chunks_balances_and_covers():
    jobs = [("a", None, None), ("b", None, None)]
    ch = _plan_chunks(jobs, {"a": 300, "b": 30}, 16, 4)
    for key in "ab":
        mine = sorted((c["off"], c["n"]) for c in ch if c["key"] == key)
        assert sum(n for _, n in mine) == 16 and mine[0][0] == 0
    load = [sum(c["n"] * {"a": 300, "b": 30}[c["key"]] for c in ch if c["w"] == w) for w in range(4)]
    assert max(load) <= 1.5 * min(load)


@pytest.mark.slow
def test_smoke_run(tmp_path):
    from macromind.data.__main__ import main as data_main

    data = tmp_path / "ct"
    assert data_main(["build", "--out", str(data), "--synthetic", "3", "--synthetic-range", "5-6", "--workers", "1"]) == 0
    split = tmp_path / "split.json"
    names = sorted(p.name.split(".")[0] for p in data.glob("*.pkl.gz"))
    split.write_text(json.dumps({"train": names[:2], "test": names[2:]}))
    out = tmp_path / "run"
    assert main(["--data", str(data), "--split", str(split), "--smoke", "--out", str(out), "--device", "cpu"]) == 0
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert any("iter" in r for r in log) and any("eval_iter" in r for r in log)
    ck = torch.load(out / "policy.pt", weights_only=False)
    assert ck["meta"]["size"] == "S" and ck["inference"]["k"] == 64
    st = torch.load(out / "state.pt", weights_only=False)
    assert st["iter"] >= 1
    # resume continues from the saved counters
    assert main(["--data", str(data), "--split", str(split), "--smoke", "--out", str(out), "--device", "cpu", "--resume"]) == 0
