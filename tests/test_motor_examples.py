"""Recorded motor actions should be directly usable with the live observation and reward API."""

import copy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("pettingzoo")
from atompile import guide
from atompile.snapshot import Snapshot
from nanollm.rival import program
from nanollm.workshop import motor_archive as archive
from nanollm.workshop import motor_examples as examples


def draws():
    codes = ["006000059000002000", "006000059007000000", "006000059000004001", "006000059004005015"]
    return [
        dict(code=s, probabilities=np.eye(61)[list(program.Edit.parse(s).values)].tolist())
        for s in codes
    ]


def test_mask_and_shape():
    assert examples.extract(draws()).shape == (4, 6, 61)
    for kind in ("illegal", "empty", "impossible", "nonfinite", "short"):
        moves = draws()
        p = moves[1]["probabilities"][0]
        if kind == "empty":
            p[6] = 0.0
        if kind == "illegal":
            p[6], p[10] = 0.5, 0.5
        if kind == "impossible":
            p[6], p[4] = 0.0, 1.0
        if kind == "nonfinite":
            p[6] = float("nan")
        if kind == "short":
            moves.pop()
        with pytest.raises(ValueError):
            examples.extract(moves)


@pytest.fixture(scope="module")
def raw():
    path = archive.g.ROOT
    if not (path / "known/round-000/commit.json").exists():
        name = "motor-league"
        src = Path("artifacts/experiments") / name
        if name not in guide.read()["editions"] or not (src / "manifest.json").is_file():
            pytest.skip("Install Motor League or retain the original training receipts")
        # Frozen shares round zero with Motor. Known follows both in each table.
        cfg = archive.g.settings()["search"]
        offset = (2 * cfg["rounds"] - 1) * cfg["lanes"]
        db = Snapshot(src, sha256=guide.read()["editions"][name]["manifest"])
        widths = {
            "decisions": 1,
            "offers": cfg["offers"],
            "replies": cfg["children"],
            "measurements": (1 + cfg["children"]) * len(archive.g.SLOTS),
        }
        tables = {
            k: pa.Table.from_batches(
                list(db.batches(k, "train", offset=offset * w, take=cfg["lanes"] * w))
            )
            for k, w in widths.items()
        }
        assert tables["decisions"]["id"].to_pylist() == [
            f"known.000.{i:02}" for i in range(cfg["lanes"])
        ]
        return tables
    data = []
    archive.play.run(
        "known",
        path,
        limit=1,
        portable=True,
        emit=lambda i, c: data.append(archive.decisions("known", c)),
    )
    return data[0]


def first(tables):
    return [
        tables["decisions"].slice(0, 1).to_pylist()[0],
        tables["offers"].slice(0, 32).to_pylist(),
        tables["replies"].slice(0, 4).to_pylist(),
        tables["measurements"].slice(0, 20).to_pylist(),
    ]


def test_signals_match_the_live_game(raw, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("Archived observations may not run new simulations")

    monkeypatch.setattr(examples.motor, "measure", refuse)
    monkeypatch.setattr(examples.motor, "ARMS", ("known",))

    class DB:
        def batches(self, name, split, *, batch_size):
            assert split == "train"
            yield from raw[name].to_batches(max_chunksize=7)

    it = examples.rounds(DB())
    r = next(it)
    expected, _, replies, _ = first(raw)
    assert r["id"] == "known.000.00"
    assert r["observation"].shape == r["next_observation"].shape == (138,)
    assert r["menu"].shape == (266,) and r["offer"] == 6 and r["action"].shape == (4, 6)
    assert r["terminal"] and r["choice"] == expected["choice"]
    assert r["codes"] == [v["code"] for v in replies]
    assert r["prompt"] == expected["prompt"]
    np.testing.assert_array_equal(r["rewards"], [v["reward"] for v in replies])
    np.testing.assert_array_equal(r["advantage"], [v["advantage"] for v in replies])
    assert r["reward"] == pytest.approx(r["rewards"].mean())
    assert r["physical"].shape == (5,)
    for _ in range(11):
        next(it)
    with pytest.raises(ValueError, match="Missing or mixed"):
        next(it)


@pytest.mark.parametrize(
    "key",
    ["id", "offer", "pose", "case", "diagnosis", "advantage", "choice", "code", "prompt", "extra"],
)
def test_detect_changes_to_a_recorded_round(raw, key):
    decision, offers, answers, measurements = first(raw)
    if key == "id":
        decision["round"] = 2
    if key == "offer":
        offers[6]["selected"] = False
    if key == "pose":
        measurements[3]["clock"] += 1
    if key == "case":
        measurements[7]["case"] = "warm_forward"
    if key == "diagnosis":
        decision["diagnosis"] = -1
    if key == "advantage":
        answers[-1]["advantage"] += 0.003
    if key == "choice":
        decision["choice"] = -1
    if key == "code":
        answers[1]["code"] = answers[0]["code"]
    if key == "prompt":
        decision["prompt"] += " "
    if key == "extra":
        measurements.append(copy.deepcopy(measurements[0]))
    duel = examples._Replay()
    try:
        with pytest.raises(ValueError):
            duel.recover(decision, offers, answers, measurements)
    finally:
        duel.close()
