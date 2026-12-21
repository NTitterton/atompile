from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from atompile.tasks import Example
from nanollm.gears import transfer as t
from nanollm.posttrain.arena import Payoffs, details

PLAN = t.read(Path("configs/transfer.json"))


def drive(load=360, speed=54, n=0):
    brief = t.MovingBrief("S8-H16", 1, 2, 2, 2, load, speed, 8, "delivery")
    return Example(
        "test",
        "mesh/S8-H16",
        "drive",
        "moore",
        "S8-H16",
        (),
        f"{load} {speed} {n}",
        t.GEAR_ACTIONS,
        "220",
        details(brief),
    )


def test_sampling_ignores_order_and_target_and_keeps_all_cells():
    items = [drive(*key) for key in product(t.kinetic.DUTY, (18, 54), range(4))]

    def sample(data):
        return [(j, r.id) for j, r in t.select(data, 3, ("S8-H16",))]

    assert len(sample(items)) == 24
    assert sample(items) == sample([replace(r, answer="001") for r in reversed(items)])
    with pytest.raises(ValueError, match="Insufficient"):
        sample(items[2:])
    with pytest.raises(ValueError, match="repeated"):
        sample(items + [items[-1]])


def test_selection_preserves_first_tie_and_unused_ranks():
    v = np.zeros((75, 36))
    v[1:3] = 1
    v[-1] = 2
    game = Payoffs(t.GEAR_ACTIONS, v, v > 0, 0, 0)
    order = ["000", "002", "001", "010", "011"]
    moves = {k: order[:] for k in t.SOURCES}
    decisions = t.decisions("id", game, moves)
    assert list(decisions) == PLAN["policies"]
    assert decisions["screen_75"]["move"] == "442"
    assert decisions["self_play"]["move"] == "000"
    assert decisions["self_play_5"]["move"] == "002"
    assert decisions["revised_5"]["move"] == "002"
    assert t.decisions("id", game, moves) == decisions
    moves["self_play_revised"][0] = "111"
    with pytest.raises(ValueError, match="proposal"):
        t.decisions("id", game, moves)


def test_signs_refinement_and_failures():
    b = t.MovingBrief("S8-H16", 1, 2, 2, 2, -810, 18, 12, "reaction")
    runs = {k: (trial, step) for k, trial, step in t.conditions(PLAN, b, 0)}
    assert runs["near"][0]["load_pn_nm"] == pytest.approx(-1093.5)
    assert runs["reverse"][0]["cold"] and runs["reverse"][0]["load_pn_nm"] == 810
    assert runs["half_step"] == ({"start": 0}, 0.0025)
    assert len(list(t.conditions(PLAN, b, 1))) == 4
    bad = dict(status="unseated", admissible=False, accurate=False, utility=-1, steps=0)
    good = dict(
        status="completed",
        steps=100,
        admissible=True,
        accurate=True,
        utility=0.25,
        delivery_fraction=0.8,
        load_work_ev=0.8,
        positive_work_ev=1.0,
        delta_energy_ev=0.0,
    )
    row = t.scores([good, bad, bad, bad])
    assert row["delivery"] == pytest.approx(0.2) and not row["all_passed"]
    assert row["pass_fraction"] == 0.25
    data = {}
    choices = {
        key: dict(
            move="001" if key == "self_play" else "000",
            short_utility=0.0,
            short_nominal_pass=False,
            short_all_pass=False,
            calls=1,
        )
        for key in PLAN["policies"]
    }
    requests = [dict(brief=dict(mesh=b.mesh, load=b.load, pitch=b.pitch), selected=choices)] * 3
    for i in range(3):
        data[i, "000"] = {k: bad for k, _, _ in t.conditions(PLAN, b, i)}
        data[i, "001"] = dict(data[i, "000"], nominal=good)
    summary = t.summarize(dict(config=PLAN, requests=requests), data)
    assert summary["simulations"] == 26
    assert summary["policies"]["self_play"]["refinement"]["changed"] == 1
    assert summary["policies"]["self_play"]["overall"]["passed"] == 3
    assert summary["contrasts"]["self_play_vs_supervised"]["delivery"][
        "difference"
    ] == pytest.approx(0.2)


def test_joined_partitions_check_geometry_build_and_motion(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from atompile import cycles
    from atompile.fetch import atomic_json
    from atompile.release import Package

    mesh = SimpleNamespace(driver=SimpleNamespace(teeth=8), follower=SimpleNamespace(teeth=16))
    monkeypatch.setattr(t, "grid_for", lambda _: SimpleNamespace(mesh=mesh))
    monkeypatch.setattr(
        t.MovingBrief,
        "physical",
        lambda self, action: dict(span_angstrom=80.0, axial_angstrom=0.0, clock=0),
    )
    monkeypatch.setattr(
        t, "compiled", lambda: dict(os="fixture", arch="arm", trajectory="sim", contact="energy")
    )
    bad = dict(
        status="unseated",
        admissible=False,
        accurate=False,
        utility=-1,
        steps=0,
        reason="no initial pose",
    )
    monkeypatch.setattr(t.tandem, "evaluate", lambda *a, **k: bad.copy())
    selected = {
        key: dict(
            move="001" if key == "self_play" else "000",
            short_utility=0.0,
            short_nominal_pass=False,
            short_all_pass=False,
            calls=1,
        )
        for key in PLAN["policies"]
    }
    requests = [
        dict(id=drive(n=i).id, brief=json.loads(drive(n=i).details), selected=selected, slot=i)
        for i in range(3)
    ]
    plan = dict(config=PLAN, requests=requests, cad="a", briefs="b", code=t.source_hashes())
    root = tmp_path / "runs"
    identity = t.write_plan(root, plan)
    with pytest.raises(ValueError, match="digest mismatch"):
        t.read_plan(root, PLAN, "e" * 64)
    t.run(plan, root, 2, subset=[0, 2])
    with pytest.raises(FileNotFoundError):
        t.run(plan, root)
    t.run(plan, root, 2, subset=[1])
    output, builds = t.run(plan, root)
    assert len(builds) == 3 and len(output) == 6
    report = t.summarize(plan, output)
    report["recipe"] = identity
    dest = tmp_path / "cycles"
    cycles.build(dest, plan, output, report)
    pkg = Package(tmp_path / "package")
    pkg.files["data/cad/reference/reference.parquet"] = {"sha256": "a"}
    pkg.files["data/design/test/drive.parquet"] = {"sha256": "b"}
    cycles.add_release(pkg, dest)
    assert pkg.totals["gear_cycles"]["test"] == 26
    sample = root / "runs/001-001.json"
    item = t.read(sample)
    item["build"]["trajectory"] = "other"
    atomic_json(sample, item)
    with pytest.raises(ValueError, match="build changed"):
        t.run(plan, root)
