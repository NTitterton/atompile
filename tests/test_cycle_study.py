"""Validate the matched teaching protocol, label join, control replicas and sealed predictions."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears.surface import Grid
from nanollm.posttrain.moving_arena import MovingBrief


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("cycle_labels")


def make_grades(name, stress, old):
    return [
        dict(
            id=name,
            teacher=arm,
            condition=case,
            phase="primary",
            code=code,
            admissible=v is not None,
            delivery=v or 0.0,
        )
        for arm, code, scores in (("robust_target", "140", stress), ("nominal_target", "211", old))
        for case, v in enumerate(scores)
    ]


def test_pairing_and_tie_break(lab):
    tie = make_grades("t", [0.75, None, None, 0.75], [None, 0.75, 0.75, None])
    better = make_grades("a", [None, 0.5, 0.5, None], [0.5] * 4)
    extra = dict(tie[0], phase="refined", delivery=1)
    a, b = list(lab.decisions([*tie, *reversed(better), extra], range(4)))
    assert a["id"] == "a" and a["cycle_target"] == "211" and a["difference"] == 0.25
    assert b["cycle_target"] == "140" and b["difference"] == 0
    assert a["cycle_passes"] == 4 and b["cycle_passes"] == 2
    for bad in (
        tie[:-1],
        tie * 2,
        [dict(tie[0], code="111"), *tie[1:]],
        [dict(tie[0], admissible=False), *tie[1:]],
    ):
        with pytest.raises(ValueError):
            list(lab.decisions(bad, range(4)))


def test_change_only_matched_drive(lab):
    torch = pytest.importorskip("torch")
    teacher = importlib.import_module("cycle_study")
    keys = teacher.ACTION_ID
    targets = torch.tensor([keys["140"]] * 3)
    rows = [
        SimpleNamespace(id=str(i), split="train", task=task, answer="211", actions=("140", "211"))
        for i, task in enumerate(("gear", "drive", "drive"))
    ]
    train = SimpleNamespace(
        rows=rows,
        robust=targets,
        solved=torch.tensor([True, True, False]),
        allowed=torch.ones((3, len(keys)), dtype=torch.bool),
    )

    # Provide a batch length without relying on torch's data loader.
    class Train(SimpleNamespace):
        def __len__(self):
            return len(self.rows)

    batch = Train(**vars(train))
    spec = dict(population=2, changed=1)
    record = dict(
        id="1", nominal_target="211", robust_target="140", cycle_target="211", difference=0.25
    )
    alt = teacher.relabel(batch, [record], spec)
    assert alt.tolist() == [keys["140"], keys["211"], keys["140"]]
    assert train.robust.tolist() == [keys["140"]] * 3
    for wrong in (
        dict(record, id="0"),
        dict(record, cycle_target="140"),
        dict(record, difference=0),
    ):
        with pytest.raises(ValueError):
            teacher.relabel(batch, [wrong], spec)


def test_repeated_control_and_matched_arms(lab):
    raw = Path("reports/cycle-study.json")
    note = json.loads(raw.read_bytes())
    replay = json.loads(Path("reports/cycle-replay.json").read_bytes())
    cfg = lab.settings()
    original = json.loads(lab.PREVIOUS.read_bytes())
    assert note["cfg"]["protocol"] == cfg
    assert replay["source"] == digest(raw)
    assert replay["exports"] == note["export"]
    assert replay["totals"] == dict(choices=0, legal=0, top5=0, decisions=19 * 2432)
    assert replay["peft"] == dict(choices=0, legal=0, top5=0, decisions=2432, max_mass_error=0.0)
    assert note["totals"]["sft"]["prompts"] == 8563 * 6 * 6
    assert note["totals"]["rl"]["duels"] == 13008 * 16 * 6 * 6
    assert note["cfg"]["teaching"]["changed"] == 479
    assert note["cfg"]["teaching"]["eligible"] == 1414
    assert note["control_matches"] == 9
    assert len(note["runs"]) == 6
    assert all(
        note["cfg"][key] == original["cfg"][key]
        for key in ("machines", "labels", "selection", "sft", "rl", "bootstrap", "seeds")
    )
    left, right = cfg["training"]["arms"]
    assert note["export"]["arm"] == right
    for arm in (left, right):
        pairs = [r for r in note["runs"] if r["arm"] == arm]
        assert [p["seed"] for p in pairs] == cfg["training"]["seeds"]
        for r in pairs:
            assert r["parameters"] == 249984
            assert len(r["epochs"]) == 12
            for stage, block in r["checkpoints"].items():
                possible = {
                    "sft": r["epochs"][:6],
                    "last": r["epochs"][-1:],
                    "selected": r["epochs"],
                }[stage]
                best = max(possible, key=lambda x: x["validation"])
                assert all(block[k] == best[k] for k in ("validation", "phase", "epoch"))
                if arm == left:
                    repeated = next(
                        x for x in original["runs"] if (x["arm"], x["seed"]) == (arm, r["seed"])
                    )
                    assert block == repeated["checkpoints"][stage]
        best = max(pairs, key=lambda r: r["checkpoints"]["selected"]["validation"])
        assert best["seed"] == note["ranking"]["arms"][arm]["seed"]
    for k, v in note["contrasts"].items():
        a, b = [note["means"][arm][k] for arm in (right, left)]
        diff = np.subtract(a["scores"], b["scores"])
        assert np.allclose(v["seeds"], diff, rtol=0, atol=1e-15)
        assert v["delta"] == pytest.approx(diff.mean(), abs=1e-15)
        for t, row in v["tasks"].items():
            gain = sum(row["gained"]) - sum(row["lost"])
            assert gain == pytest.approx(3 * (a["tasks"][t]["passes"] - b["tasks"][t]["passes"]))


def test_test_grid_physical_deduplication(lab):
    panel = importlib.import_module("cycle_panel")
    cfg = lab.settings()
    read = json.loads(lab.TRANSFER.read_bytes())

    def fake(n):
        return SimpleNamespace(teeth=n)

    mesh = SimpleNamespace(key="S8-H16", driver=fake(8), follower=fake(16))
    grid = Grid(mesh, 0)
    brief = MovingBrief("S8-H16", 1, 2, 1, 1, 360, 54, 9, "delivery")
    p = dict(panel.setups(grid, brief, "211", read, 0))
    assert p["nominal"].dt == 0.005 and p["half_step"].dt == 0.0025
    assert p["far"].load == 360 * 1.35 and p["near"].scale == 1.005
    assert p["reverse"].cold and p["reverse"].load == -360
    assert all(k.pitches == 16 for k in p.values())
    schedules = list(panel.policies(cfg))
    assert len(schedules) == 13
    rows = [
        dict(
            id=str(i),
            slot=i,
            brief=dict(vars(brief), support=9 + i),
            choices={name: "211" if i or stage == "sft" else "141" for stage, name in schedules},
        )
        for i in range(2)
    ]
    jobs, first, links = panel.tasks(dict(requests=rows, settings=cfg), {mesh.key: grid}, read)
    assert len(jobs) == 10 and len(links) == 3
    assert first[p["near"]] == "selected" and first[p["half_step"]] == "sft"
    assert links["0", "211"]["nominal"] == links["1", "211"]["nominal"]


def test_preserve_counts_exactly(lab):
    pytest.importorskip("torch")
    match = importlib.import_module("cycle_score").same_effects
    assert match({"x": [1, 0.5]}, {"x": [1, 0.5 + 1e-16]})
    assert not match({"x": [1, 0.5]}, {"x": [1, 0.5 + 1e-13]})
    assert not match({"x": 1}, {"x": True})
    assert not match([1, 2], [1])
