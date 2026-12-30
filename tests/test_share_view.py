"""The load explorer must reproduce the weighted scalar and every dose comparison."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from atompile import shared_load as api


@pytest.fixture(scope="module")
def view():
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import share_view

        yield share_view


@pytest.fixture(scope="module")
def preview(view):
    return view.sources(False)


def test_assets(view, preview):
    page = view.build(preview)
    assert len(page) < 500000 and "{{DATA}}" not in page
    assert page.count('type="application/json"') == 1 and "fetch(" not in page
    assert "atomCount" in page
    with pytest.raises(ValueError):
        view.build({"id": "</script>"})


def test_geometry(view, preview):
    _, fleet = view.op.early.plan()
    for item in preview["bodies"]:
        part = fleet[item["id"]]
        a = np.frombuffer(base64.b64decode(item["xyzt"], validate=True), dtype="<i2").reshape(-1, 4)
        tag = a[:, 3]
        z, x = part.atoms.numbers, part.atoms.xyz
        assert len(a) == item["atomCount"] == len(z)
        assert np.allclose(a[:, :3] / preview["scale"], x, rtol=0, atol=0.00100001)
        assert np.array_equal(z == 1, tag == -1)
        for j, field in enumerate(api.unit(z, x)):
            assert np.array_equal(field.any(axis=1), tag == j + 1)
        assert np.array_equal(api.free_states.field(z, x, 0)[0], tag == 9)


def test_estimates(view, preview):
    plan = view.ss.s.check(view.rt.bounds.PLAN)
    assert [d["id"] for d in preview["bodies"]] == list(view.ORDER)
    for d in preview["bodies"]:
        q = plan["drawings"][d["id"]]
        force = np.array(d["forces"])
        assert len(d["tests"]) == 16
        for k, w in d["layouts"].items():
            assert min(w) >= 0 and sum(w) == pytest.approx(1)
            val = w @ np.array(d["matrix"]) @ w
            if k == "eight":
                assert np.linalg.norm(w @ force) < 1e-5
                assert d["balanced"] * val <= 40000 < (d["balanced"] + 1) * val
            elif k == "free":
                assert val == pytest.approx(d["best"], abs=1e-6)
                continue
            assert val == pytest.approx(q["layouts"][k]["deflection_mdeg"])
        for run in d["tests"]:
            assert sum(run["w"]) == max(run["w"]) == 1 and run["torque"] in (500, 1000)
            assert len(run["angle"]) == 2
            assert all(run["returned"])


@pytest.mark.skipif(
    not Path("reports/rim-thresholds.json").is_file()
    or not Path("reports/shared-load.json").is_file(),
    reason="Waiting for the two sets of simultaneous pushes",
)
def test_measured(view):
    data = view.sources(True)
    for d in data["bodies"]:
        rows = d["tests"]
        assert len(rows) == len({(tuple(u["w"]), u["torque"]) for u in rows}) == 24
        assert len([r for r in rows if r["w"] == d["layouts"]["eight"]]) == 5
    if view.FILE.is_file():
        assert view.FILE.read_text() == view.build(data)
        assert (
            json.loads(
                view.FILE.read_text()
                .split('type="application/json" id="data">')[1]
                .split("</script>")[0]
            )
            == data
        )

    # Both signed values round to 40.00, but the positive one fails.
    gear = next(item for item in data["bodies"] if item["id"] == "reinforced")
    boundary = next(v for v in gear["tests"] if v["torque"] == gear["balanced"])
    assert [round(x, 2) for x in boundary["angle"]] == [40.0, 40.0]
    assert boundary["angle"][0] > 40 > boundary["angle"][1]
    assert boundary["passed"] == [False, True]
