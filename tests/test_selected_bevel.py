"""The timing of a comparison must be independent of the build being displayed."""

import importlib
import json
import re
from pathlib import Path

import numpy as np


def test_public_launch_comparisons(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    demo = importlib.import_module("selected_bevel")
    page = Path("examples/bevel/selected.html").read_text()
    (raw,) = re.findall(r'<script type="application/json" id="data">(.*?)</script>', page)
    data = json.loads(raw)
    trials = data["trials"]
    assert len(trials) == 12
    assert data["rotors"] == demo.view.bodies()
    assert len({t["label"] for t in trials}) == 3
    assert {t["goal"] for t in trials} == {894, 851, -894, -851}
    paths = {}
    for case, index, label, design, _, rows in demo.comparisons():
        for row in rows:
            load = row["trial"]["load"]
            (item,) = [t for t in trials if t["label"] == label and t["goal"] == load]
            assert item["inspection"] == {"case": case, "index": index}
            assert item["design"] == row["design"]
            assert item["failures"] == row["violations"]
            assert item["delivery"] == row["delivery"]
            assert item["step"] == 5 and item["status"] == "completed"
            assert item["gates"] == demo.command.settings()["gates"]
            assert np.array_equal(
                demo.view.geometry.assembly().offsets(design.mount), item["offsets"]
            )
            points = demo.series(item)
            assert (np.diff(points[:, 0]) > 0).all()
            paths[index, load] = points
            assert points[0, 0] == 0 and points[-1, 0] == row["elapsed_ps"]
            assert np.isclose(points[-1, 6], row["load_ev"])
            mesh, torque, gap, guide, phase = item["marks"]
            assert np.isclose(points[mesh, 3], row["peak_nn"]["mesh"])
            assert np.isclose(abs(points[torque, 4]), row["peak_input_pn_nm"])
            assert np.isclose(points[gap, 5], row["r_over_sigma"])
            top = max(row["peak_nn"]["guide_a"], row["peak_nn"]["guide_b"])
            assert np.isclose(points[guide, 7], top)
            error = abs(points[phase, 2] - points[phase, 1]) / demo.view.geometry.PITCH
            assert np.isclose(error, row["phase_teeth"], atol=1e-6)
    for load in (894, 851, -894, -851):
        winner = paths[1858, load]
        assert np.array_equal(winner[:, 0], paths[1280, load][:, 0])
        control = paths[1856, load]
        assert np.array_equal(winner[:, [0, 1, 2, 3, 5, 6]], control[:, [0, 1, 2, 3, 5, 6]])
        assert not np.allclose(winner[:, 4], control[:, 4])
