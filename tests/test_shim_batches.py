"""Recover changes in players and machines without rerunning a simulator."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atompile import guide
from atompile import shim_results as pairs


@pytest.fixture
def batches(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import check_shim_batches

    return check_shim_batches


@pytest.fixture
def raw(batches):
    raw = {}
    for k, (role, _) in batches.ROLES.items():
        width = 14 if k == "base" else 8 if role == "tester" else 6
        values = np.zeros((3, width))
        values[:, 0] = 1
        if k == "base":
            values[:, 6] = 2
        if role == "tester":
            values[:, 0] = 5
            values[:, 1] = 4
        raw[k] = values.tolist()
    choices = {k: [int(role == "tester")] * 3 for k, (role, _) in batches.ROLES.items()}
    return dict(logits=raw, choices=choices)


def test_scores_and_raw_digits(batches, raw):
    base = batches.summarize(raw["logits"], raw["choices"], raw)
    assert base["policies"]["2731503-tester"]["actions"] == "111"
    assert base["policies"]["base"]["changed"] == []
    new = deepcopy(raw)
    new["logits"]["2731503-league"][0][4] = 2
    new["choices"]["2731503-league"][0] = 4
    new["logits"]["base"][0][6] = 0
    with pytest.raises(ValueError, match="disagree"):
        batches.summarize(new["logits"], new["choices"], raw)
    for s in pairs.SEEDS:
        new["choices"][f"{s}-tester"][0] = 0
    check = batches.summarize(new["logits"], new["choices"], raw)
    assert check["policies"]["2731503-tester"]["changed"] == [0]
    x = check["policies"]["2731503-league"]
    assert (x["actions"], x["max_previous_margin"], x["max_change"]) == ("EAA", 1, 2)
    assert check["raw_sha256"] != base["raw_sha256"]


@pytest.mark.parametrize(
    "error", ["width", "player", "ledger", "symbol", "short", "pin", "nonfinite"]
)
def test_missing_or_inconsistent_paths(batches, raw, error):
    ref = batches.summarize(raw["logits"], raw["choices"], raw)
    record = {"paths": {k: deepcopy(ref) for k in batches.SHAPES}}
    assert len(batches.validate_routes(record, raw, 3)) == 4
    path = record["paths"]["prefix"]["policies"]
    if error == "width":
        record["paths"].pop("last")
    elif error == "player":
        path.pop("2731503-tester")
    elif error == "ledger":
        path["2731503-league"]["changed"] = [2]
    elif error == "symbol":
        path["base"]["actions"] = "A0A"
    elif error == "short":
        path["base"]["actions"] = "A"
    elif error == "pin":
        record["paths"]["published"]["raw_sha256"] = "1" * 64
    elif error == "nonfinite":
        raw["logits"]["base"][0][0] = float("nan")
        with pytest.raises(ValueError, match="logit"):
            batches.summarize(raw["logits"], raw["choices"], raw)
        return
    with pytest.raises(ValueError):
        batches.validate_routes(record, raw, 3)


def test_two_letters_one_build(batches, raw):
    actions = {key: dict(action=raw["choices"][k][0]) for k, key in batches.ROLES.items()}
    row = dict(
        score=[1, 0, 0, 1, 0, 0],
        passed=[[1] * 8, [0] * 8, [0] * 8] * 2,
        candidate=[0, 1, 2, 0, 1, 2],
    )
    paths = {k: {key: np.array(v) for key, v in raw["choices"].items()} for k in batches.SHAPES}
    paths["single"]["2731503-league"][:2] = [3, 1]
    out = batches.measure([(row, actions)] * 3, paths)
    assert out["published"]["primary"]["mean"] == 0
    assert out["single"]["primary"]["mean"] == pytest.approx(-1 / 9)
    pick = out["single"]["policies"]["league"]
    assert pick["changes"] == [2, 0, 0]
    assert pick["physical_changes"] == [1, 0, 0]
    assert pick["challenged"] == pytest.approx(8 / 9)
    assert pick["lost"] == [1, 0, 0]
    paths["published"]["base"][1] = 4
    with pytest.raises(ValueError, match="public"):
        batches.measure([(row, actions)] * 3, paths)


def test_original_only(batches):
    root = Path("artifacts/tables/shims")
    if "shims" not in guide.read()["editions"] or any(
        not (root / "data" / t / s).is_dir() for t, s in pairs.TEST
    ):
        pytest.skip("Fetch both public Shims test tables")
    data = json.loads(batches.CHOICES.read_bytes())["scores"]
    scores = batches.summarize(data["logits"], data["choices"], data)
    paths = batches.validate_routes(dict(paths=dict.fromkeys(batches.SHAPES, scores)), data, 256)
    db = pairs.Snapshot(root, sha256=guide.read()["editions"]["shims"]["manifest"])
    out = batches.measure(pairs.read(db)["test"], paths)
    assert all(v == out["published"] for v in out.values())
    primary = json.loads(Path("reports/shims.json").read_bytes())["primary"]
    assert out["published"]["primary"] == pytest.approx(primary)
    assert out["single"]["policies"]["league"]["complete"] == [21, 22, 20]
    assert out["last"]["policies"]["tester"]["frequencies"] == [0] * 7 + [768]


def test_measured_shapes_and_scores(batches):
    raw = json.loads(batches.REPORT.read_bytes())
    recorded = json.loads(batches.SCORES.read_bytes())
    ref = json.loads(batches.CHOICES.read_bytes())["scores"]
    paths = batches.validate_routes(raw, ref, 256)
    assert recorded["runs"] == batches.digest(batches.REPORT)
    assert raw["script"] == batches.digest(Path(batches.__file__))
    assert raw["decisions"] == batches.digest(batches.CHOICES)
    assert raw["activations"]["1"] != raw["activations"]["8"]
    assert recorded["data"] == guide.read()["editions"]["shims"]["manifest"]
    assert set(paths) == set(recorded["panels"])
    for group, actions in paths.items():
        panel = recorded["panels"][group]
        assert panel["primary"]["high"] < 0
        for role in ("base", *pairs.ROLES):
            info = panel["policies"][role]
            keys = ["base"] if role == "base" else [f"{seed}-{role}" for seed in pairs.SEEDS]
            changed = np.array([actions[k] != paths["published"][k] for k in keys])
            assert info["changes"] == changed.sum(1).tolist()
            assert info["sites"] == int(changed.any(0).sum())
    s = recorded["panels"]["single"]["policies"]["league"]
    assert s["changes"] == s["physical_changes"] == [60, 53, 45]
    assert s["sites"] == 101
    assert sum(s["lost"]) == 8 and sum(s["gained"]) == 9
    keys = [f"{i}-league" for i in pairs.SEEDS]
    for k in keys:
        assert paths["single"][k][0] == np.argmax(raw["first"][k])
