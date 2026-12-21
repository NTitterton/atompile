"""Independent checks for the Cartesian placement game and the order of its 24 test cells."""

import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def menu(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("full_menu")


def test_each_code_maps_to_the_exact_mechanical_trial(menu):
    spec, cfg = menu.settings()
    records = []
    for m in menu.LOW:
        b = menu.rt.MovingBrief(
            mesh=m,
            start=1,
            stride=4,
            axial_start=2,
            axial_stride=2,
            load=-810,
            pitch=54,
            support=12,
            goal="tracking",
        )
        records.extend([b, replace(b, goal="reaction", support=6), replace(b, pitch=18)])
    moves, reps, links = menu.assignment(records, cfg)
    assert links.shape == (30, 75, 4)
    assert len(moves) == len(reps) == len(set(moves)) == 75 * 5 * 10
    np.testing.assert_array_equal(links[0::3], links[1::3])
    np.testing.assert_array_equal(links[0::3, :, 1:], links[2::3, :, 1:])
    assert np.all(links[0::3, :, 0] != links[2::3, :, 0])
    protocol = menu.panel.read(menu.panel.source.TRANSFER)
    for i, b in enumerate(records):
        grid = menu.rt.Grid(menu.geometry(b.mesh), 0)
        for j, code in enumerate(menu.MENU):
            if b.mesh in spec["groups"]["train"]:
                expected = [
                    k for p, case, k in menu.rt.conditions(grid, b, code, cfg) if p == "primary"
                ]
            elif b.mesh in spec["groups"]["test"]:
                expected = [k for case, k in menu.panel.setups(grid, b, code, protocol, 1)]
            else:
                expected = []
                for c in cfg["cases"].values():
                    span, axial, clock = menu.rt.placement(grid, b, code)
                    x = moves[links[i, j, len(expected)]]
                    assert x.span == span + c.get("span_delta", 0.0)
                    assert x.axial == axial + c.get("axial_delta", 0.0) and x.clock == clock
                    assert x.load == b.load * c.get("load_multiplier", 1.0)
                    assert x.pitch == c.get("pitch_ps", b.pitch) and x.dt == spec["step_ps"]
                    expected.append(x)
            assert [moves[h] for h in links[i, j]] == expected


def test_schedule_counts_and_group_boundaries(menu):
    jobs = importlib.import_module("full_motions")
    doc = json.loads(jobs.RECEIPT.read_bytes())
    assert menu.digest(jobs.RECEIPT) == jobs.PIN
    assert menu.digest(menu.CONFIG) == doc["protocol"]
    assert tuple(doc["action_order"]) == menu.MENU
    grid = doc["splits"]
    assert sum(item["motions"] for item in grid.values()) == 147072
    rows = [r for block in grid.values() for r in block["roles"].values()]
    assert sum(r["requests"] for r in rows) == 10944
    assert sum(r["grades"] for r in rows) == 3283200
    counts = grid["test"]["counts"]
    assert len(counts) == 24 and sum(x[-1] for x in counts) == 336
    assert {sum(n for g, _, _, n in counts if g == m) for m in menu.rt.GEARS["test"]} == {112}
    assert min(x[-1] for x in counts) == 1
    assert max(x[-1] for x in counts) == 30
    assert len(set().union(*(b["meshes"] for b in grid.values()))) == 10


def test_resume_and_mutual_exclusion(menu, tmp_path):
    jobs = importlib.import_module("full_motions")
    order = list(range(97))

    def evaluate(i):
        path = tmp_path / str(i)
        if path.exists():
            return None
        with path.open("x") as fp:
            fp.write(str(i))
        return "done"

    def launch(_):
        return jobs.work(tmp_path, order, evaluate, 2).get("done", 0)

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sum(pool.map(launch, range(3))) == 97
    assert launch(4) == 0
    assert [int((tmp_path / str(i)).read_text()) for i in order] == order
