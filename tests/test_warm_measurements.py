"""Exercise scoring on an eight-seed synthetic test that includes interrupted readings."""

import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import warm_rim as score
from nanollm.workshop import warm_rim as m
from nanollm.workshop import warm_starts as p
from nanollm.workshop import warm_steps as s


def fake(gear=0):
    cfg = p.settings()
    cfg.update(hold_fs=5, heating_fs=5, sample_fs=1, read_after_fs=3)
    a = np.array([[1.0, 1, 0], [21.0, 0, 0], [40.0, 0, 2], [0, 45.0, 1]])
    b = m.Fixture(np.array([6, 6, 1, 6]), a, a)
    ref = dict(potential_eV=0.0, dof=len(b.mass), name=cfg["fixtures"][gear]["name"])
    g = SimpleNamespace(fixture=b, zero=np.column_stack((a, np.zeros_like(a))), meta=ref)

    def energy(x):
        r = x - a
        return float(np.sum(r**2)), -2 * r

    e = SimpleNamespace(compute=energy, version=p.VERSION)
    return cfg, g, e


def example(cfg, job, g, e):
    q, v, bath = s.startup(cfg, job, g.fixture)
    arms = {}
    for name, tau in s.phases(cfg, job).items():
        a, raw = s.phase(g, e, job, cfg, q, v, name, tau, bath if name == "heat" else None)
        arms[name] = a
        if name == "heat":
            q, v, _ = s.endpoint(a, g.fixture, raw)
    return dict(job=job, arms=arms)


def fixture():
    cfg, g, e = fake()
    jobs = p.jobs(cfg)
    plan = dict(
        cases=jobs,
        fixtures=[fake(i)[1].meta for i in range(3)],
        columns=list(score.COLUMNS),
        sample_interval_fs=cfg["sample_fs"],
    )
    return cfg, plan, [example(cfg, j, g, e) for j in jobs]


def test_complete_and_refinement(tmp_path):
    cfg, plan, cases = fixture()
    recorded = score.report(cfg, plan, cases)
    assert recorded["interrupted"] == 0
    assert recorded["completed_steps"] == 2940
    for values in recorded["primary"].values():
        assert values["directions"] == 16
        assert values["complete"] == values["both_after_subtraction"] == 8
    assert len(recorded["refinement"]) == 6
    for j in recorded["cases"]:
        if not j["seed"]:
            assert j["hits"] == 2
            assert abs(j["paired"]["midpoint_minus_zero_mdeg"]) < 1e-12
    f = tmp_path / "samples.gz"
    v = gzip.compress(b"".join(map(s.encode, cases)), mtime=0)
    f.write_bytes(v)
    stream = score.load_cases(f, hashlib.sha256(v).hexdigest())
    assert score.report(cfg, plan, stream) == recorded
    with pytest.raises(ValueError, match="digest"):
        score.load_cases(f, "0" * 64)


def test_thermal_drift_is_not_credit():
    a = {"read_after_fs": 10, "hold_fs": 30, "sample_fs": 10}

    def arms(shifts):
        rows = {}
        for k, d in zip(("zero", "positive", "negative"), shifts, strict=True):
            rows[k] = {
                "samples": [[x] + [0.0] * 9 for x in (1.0, 10.0, 1.0 + d / 2, 1.0 + 1.5 * d)],
                "stop": None,
            }
        return rows

    wrong = score.diagnose(arms([0.1, 0.2, 0.05]), a)
    assert wrong["hits"] == 1 and not wrong["both"] and wrong["paired"]["both_after_subtraction"]
    assert wrong["paired"]["half_difference_mdeg"] == pytest.approx(score.MDEG * 0.075)
    exact = score.diagnose(arms([0.0, 0.0, -0.01]), a)
    assert exact["hits"] == 1 and not exact["paired"]["both_after_subtraction"]
    assert not score.verdict(None, 1)
    assert not score.verdict(0, -1)


def test_stopped_cases():
    cfg, g, e = fake()
    j = p.jobs(cfg)[0]
    d = example(cfg, j, g, e)
    heat = d["arms"]["heat"]
    heat.update(
        end=None, endpoint=None, stop=dict(step=5, reason="energy"), samples=heat["samples"][:2]
    )
    with pytest.raises(ValueError, match="branch"):
        score.one_case(cfg, j, g.meta, d)
    d["arms"] = {"heat": heat}
    row = score.one_case(cfg, j, g.meta, d)
    assert row["completed_steps"] == 4 and not row["hits"] and row["paired"] is None
    assert score.summarize([row])["directions"] == 2
    j = next(r for r in p.jobs(cfg) if not r["seed"])
    d = example(cfg, j, g, e)
    a = d["arms"]["negative"]
    a.update(
        end=None, endpoint=None, stop=dict(step=1, reason="velocity"), samples=a["samples"][:1]
    )
    row = score.one_case(cfg, j, g.meta, d)
    assert row["hits"] == 1 and not row["both"] and row["paired"] is None


@pytest.mark.parametrize(
    "key",
    ["work", "energy", "peak", "heat", "step", "hash", "load", "order", "velocities", "length"],
)
def test_reject_changed_trial(key):
    cfg, g, e = fake()
    j = p.jobs(cfg)[0]
    d = example(cfg, j, g, e)
    a = d["arms"]["positive"]
    if key == "step":
        a["steps"] += 1
    elif key == "hash":
        a["initial_state"] = "0" * 64
    elif key == "load":
        a["load_pN_nm"] = -1000
    elif key == "order":
        a["branch"] = "negative"
    elif key == "length":
        a["samples"].pop()
    elif key == "velocities":
        a["start"] = "f" * 64
    elif key == "peak":
        a["samples"][-1][8] = -1.0
    else:
        a["samples"][-1][{"energy": 2, "heat": 5, "work": 6}[key]] += 1
    with pytest.raises(ValueError):
        score.one_case(cfg, j, g.meta, d)


def test_reject_changed_seed():
    cfg, plan, cases = fixture()
    cases[3]["arms"]["heat"]["start"] = cases[0]["arms"]["heat"]["start"]
    with pytest.raises(ValueError, match="Repeated heat"):
        score.report(cfg, plan, cases)
    with pytest.raises(ValueError):
        score.report(cfg, plan, cases[:-1])


def test_real_table_when_present():
    pth = Path("reports/warm-rim.json")
    if not pth.exists():
        pytest.skip("await experimental traces")
    r = json.loads(pth.read_bytes())
    cases = score.load_cases(Path("reports/warm-rim-samples.jsonl.gz"), r["samples"])
    result = score.report(
        p.settings(), json.loads(Path("reports/warm-rim-plan.json").read_bytes()), cases
    )
    assert all(r[k] == v for k, v in result.items())


def test_audit_rebuilds_real_file_layout(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from scripts.workshop import check_warm as audit

    cfg, _, _ = fake()
    cfg["seeds"] = cfg["seeds"][:1]
    jobs = p.jobs(cfg)
    engines = []
    for i in range(3):
        _, g, e = fake(i)
        g.engine = lambda *a, engine=e: nullcontext(engine)
        g.part = SimpleNamespace(
            atoms=SimpleNamespace(numbers=np.array([6, 6, 1, 6])), bonds=np.array([[0, 1], [2, 3]])
        )
        engines.append(g)
    plan = dict(
        cases=jobs,
        fixtures=[g.meta for g in engines],
        engine=p.VERSION,
        columns=list(score.COLUMNS),
        sample_interval_fs=cfg["sample_fs"],
    )
    monkeypatch.setattr(s, "validated", lambda *a: (cfg, plan))
    monkeypatch.setattr(p, "recover", lambda cfg, index, root: engines[index])
    monkeypatch.setattr(s.Simulator, "local", lambda: None)
    monkeypatch.setattr(s, "require_space", lambda *a: None)
    root = tmp_path.resolve()
    for stage in ("measure", "repeat"):
        for i in range(len(jobs)):
            s.worker((root, None, None, None, None, i, stage, 1))
    cases, proof = audit.check(cfg, plan, root, None, None, None)
    out = audit.summarize(cfg, plan, cases, proof, "a" * 64, "b" * 64)
    assert out["endpoints"] == 42
    assert out["max_force_error_eV_A"] == 0.0
    assert out["primary"]["lighter"]["directions"] == 2
    (root / "measure" / "unwanted").write_bytes(b"foreign")
    with pytest.raises(ValueError, match="file set"):
        audit.check(cfg, plan, root, None, None, None)
