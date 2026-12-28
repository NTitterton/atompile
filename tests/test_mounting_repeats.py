"""Check training-only inputs, observation timing and resumable measurements."""

import math

import numpy as np
import pytest

from nanollm.rival import league
from nanollm.workshop import mounting_repeats as study
from nanollm.workshop import shims


def test_schedules_are_training_only():
    assert [study.plan(k)["launches"] for k in study.NEW] == [6096, 6096, 3024, 3024]
    for new in study.NEW:
        spec = study.plan(new)
        assert spec["sites"] == list(range(4, 68 if new in ("long", "deep") else 132))
        assert spec["source"] == study.settings()["source"]
    for bad in ("test", "refine", "endurance", "train", "resolution", "../outside"):
        with pytest.raises(ValueError):
            study.plan(bad)
    for bad in ("test", "refine", "endurance"):
        with pytest.raises(ValueError):
            study.mode(bad)


def test_long_time_grid_fits_integrators():
    steps = []
    for i in study.indices("deep"):
        site = shims.sites()["train"][i]
        for case in site.trials():
            pitch = case["pitch_ps"]
            steps.append(2 * math.ceil(24 * pitch / study.mode("deep")["dt"]))
            assert study.rows.speed_grid(case, study.mode("deep"))[0] < 5_000_000
    assert 1_900_000 < max(steps) <= 2_000_000


def sample(direction=1, *, count=14, end=None):
    if end is None:
        end = count
    result = dict(
        steps=end,
        requested_steps=count,
        pitches=48,
        failures=[],
        request=dict(support_nn=8, pitch_ps=3),
        target_driver_rad_ps=2 * direction,
        ratio=0.5,
        late_throughput=1.0,
        status="completed" if end == count else "slipped",
    )
    trace = np.zeros((end + 1, 14))
    trace[:, 0] = np.arange(end + 1) * 144 / count
    trace[:, 2] = 7.0 - direction * trace[:, 0]
    trace[:, 12] = 1.0
    return result, trace


@pytest.mark.parametrize("direction", [1, -1])
def test_interpolates_both_directions(direction):
    r, z = sample(direction)
    data = study.windows(r, z)
    assert data["angles"] == pytest.approx([7.0 - k * 3 * direction for k in (8, 16, 24, 48)])
    assert study.speeds(r, data) == pytest.approx([1.0, 1.0])
    data["angles"][-1] += 1.0
    with pytest.raises(ValueError, match="Late speed"):
        study.speeds(r, data)


def test_first_limit_violation_is_sampled_including_initial_pose():
    r, z = sample()
    z[0, 7] = 10.0
    z[1:, 7] = 11.0
    z[2, 13] = -0.30
    z[5, 13] = -0.31
    z[4, 12] = 0.68
    z[10, 12] = 0.67
    r["failures"] = list(study.LIMITS)
    obs = study.windows(r, z)
    assert (obs["support"], obs["phase"], obs["clearance"]) == (0, 5, 10)
    assert study.speeds(r, obs) == pytest.approx([1.0, 1.0])
    for issue in (dict(phase=None), dict(clearance=15), dict(support=True)):
        with pytest.raises(ValueError, match="crossing"):
            study.speeds(r, {**obs, **issue})


@pytest.mark.parametrize("end,take,early", [(4, 1, None), (5, 2, 1.0), (7, 3, 1.0)])
def test_missing_observations_are_not_zero(end, take, early):
    r, z = sample(end=end)
    obs = study.windows(r, z)
    assert sum(a is not None for a in obs["angles"]) == take
    a, b = study.speeds(r, obs)
    if early is not None:
        assert a == pytest.approx(early)
    else:
        assert a is None
    assert b is None
    obs["angles"][-1] = 0.0
    with pytest.raises(ValueError, match="horizon"):
        study.speeds(r, obs)


def test_unseated():
    r = dict(status="unseated", pitches=48)
    assert study.windows(r, None) is None
    assert study.speeds(r, None) == [None, None]
    with pytest.raises(ValueError):
        study.speeds(r, {})
    with pytest.raises(ValueError):
        study.windows(dict(status="completed"), None)


def test_verify_and_resume_cannot_replace_prior(tmp_path, monkeypatch):
    host = shims.study.identity()
    template = dict(admissible=True, steps=25, credit=0.25)
    prior = {k: {i: k + str(i) for i in [4, 5]} for k in study.EARLIER}
    monkeypatch.setattr(study, "training_inputs", lambda source: (prior, host))
    monkeypatch.setattr(study, "indices", lambda k: range(4, 6))
    monkeypatch.setattr(shims.rows, "verify", lambda b, s, m, p: shims.rows.score(p))

    def measure(pool, builds, site, spec):
        return [dict(speed=[template] * 4, torque=[template] * 4) for _ in builds], []

    monkeypatch.setattr(study, "measure", measure)

    def run(pool=None):
        return study.run("half", root=tmp_path, pool=pool, reserve=1)

    r = run(True)
    assert r == run() == run(True)
    p = tmp_path / "half" / study.filename(4)
    p.unlink()
    with pytest.raises(ValueError, match="Missing"):
        run()
    assert r == run(True)
    prior["train"][4] = "different"
    with pytest.raises(ValueError, match="request"):
        run()
    # The old receipt still exists.
    assert league.restore(p)["request"]["prior"] == ["train4", "resolution4"]


def test_published_diagnostic_is_source():
    if not study.original.REPORT.exists():
        pytest.skip("Requires published training comparison")
    assert study.digest(study.original.REPORT) == study.settings()["source"]
