"""Test angle references, accounting and the intersection of the success sets."""

import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest

from atompile import angle_tolerance as rules
from atompile.fetch import digest


def test_protocol():
    path = Path("configs/angle-tolerance.json")
    assert digest(path) == rules.PIN
    cfg = json.loads(path.read_bytes())
    rules.validate(cfg)
    for f, sha in cfg["sources"].items():
        assert digest(Path(f)) == sha
    for field, value in (("windows", 2), ("positions", 8), ("cap_eV_per_window", 240)):
        with pytest.raises(ValueError):
            rules.validate({**cfg, field: value})
    cfg["methods"]["middle-minus"][1] = 0.5
    with pytest.raises(ValueError):
        rules.validate(cfg)


def test_settings():
    equilibrium = [-0.16, -0.17, 0.12, -0.16, 0.11]
    phases = rules.settings(equilibrium)
    assert phases["unloaded"] == -0.16
    assert phases["nominal"] == 0
    assert phases["middle"] == pytest.approx(-0.025)
    for x in ("middle", "nominal"):
        assert phases[x + "-minus"] == pytest.approx(phases[x] - 0.5 / 22.5)
        assert phases[x + "-plus"] == pytest.approx(phases[x] + 0.5 / 22.5)
    equilibrium[1] = None
    with pytest.raises(ValueError):
        rules.settings(equilibrium)


def population():
    return {
        m: {
            dt: {
                key: [dict(ok=True, mean_torque_pN_nm=980.0 - i, rejected=[]) for i in range(3)]
                for key in product(range(16), rules.COLD)
            }
            for dt in rules.PANELS
        }
        for m in rules.ANGLES
    }


def test_each_step_and_each_angle_must_pass_for_the_same_start():
    pop = population()
    up, down = rules.COLD

    def miss(label, step, j, d, i):
        grades = pop[label][step][j, d]
        grades[i].update(ok=False, rejected=["support"], mean_torque_pN_nm=None)
        del grades[i + 1 :]

    miss("middle", "1.25fs", 2, down, 1)
    miss("middle-plus", "5fs", 3, up, 0)
    miss("middle-plus", "1.25fs", 4, up, 2)
    miss("middle-minus", "5fs", 5, up, 1)
    miss("middle-minus", "1.25fs", 5, up, 1)
    miss("middle-minus", "5fs", 5, down, 2)
    report = rules.summarize(pop)
    row = report["through_window"]["middle-minus"]
    assert [a["passes"] for a in row] == [32, 31, 30]
    assert row[0]["minimum_if_complete_pN_nm"] == 980.0
    assert row[1]["newly_failed"] == [(5, up)]
    assert row[1]["reasons_across_both_steps"] == {"support": 2}
    assert row[2]["disagree"] == [(5, down)]
    assert row[2]["newly_failed"] == [(5, down)]
    assert row[2]["minimum_if_complete_pN_nm"] is None
    assert row[2]["floor_on_success_pN_nm"] == 978.0
    m = report["sampled_tolerance"]["middle"]
    assert m["passes"] == 27
    assert len(m["both_directions"]) == 12
    assert m["differences_from_center"]["lost"] == [(3, up), (4, up), (5, up), (5, down)]
    assert report["sampled_tolerance"]["nominal"]["passes"] == 32
    assert report["middle_to_nominal_with_errors"]["shared"] == 27
    missing = deepcopy(pop)
    del missing["nominal"]["1.25fs"][15, down]
    with pytest.raises(ValueError):
        rules.summarize(missing)
