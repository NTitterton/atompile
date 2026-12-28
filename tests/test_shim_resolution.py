"""Check conditioning, tie treatment and paired resolution diagnostics."""

import numpy as np
import pytest

from nanollm.rival import league
from nanollm.workshop import shim_resolution as study
from nanollm.workshop import shims


def labels(bits):
    return [[dict(passed=b.tolist(), work=0.1) for b in row] for row in bits]


def test_timestep_schedule():
    assert list(study.indices()) == list(range(4, 132))
    plan = study.schedule()
    assert plan["mode"] == shims.mode("test")
    assert plan["launches"] == 6096 and plan["count"] == 128
    assert plan["training"] == study.fingerprint(shims.schedule("train"))


def test_hindsight_value():
    x = np.zeros((6, 8), int)
    assert study.value(x) == 0
    x[1, :4] = 1
    x[2, 4:] = 1
    assert study.value(x) == 0.25
    x[0, :] = 1
    assert study.value(x) == 1


def test_ties_and_duplicate_physics():
    coarse = np.zeros((2, 6, 8), int)
    fine = coarse.copy()
    coarse[0, :2, :] = 1
    fine[0, 1, :] = 1
    fine[1, 0, 7] = fine[1, 3, 7] = 1
    mask = np.ones((2, 6), bool)
    mask[1, 3:] = False
    r = study.summary(labels(coarse), labels(fine), mask)
    assert r["torque"]["changes"] == 6 and r["torque"]["physical_changes"] == 5
    assert r["torque"]["lost"] == 4 and r["torque"]["gained"] == 2
    assert r["primary"]["mean"] == pytest.approx(6 / 48)
    assert r["primary"]["low"] == pytest.approx(2 / 24)
    assert r["primary"]["high"] == pytest.approx(4 / 24)
    rank = r["rankings"]
    assert rank["set_changed"] == 2 and rank["no_overlap"] == 0
    assert rank["regret"]["mean"] == pytest.approx((0.5 + 4 / 6 / 16) / 2)
    assert rank["best_retained"]["mean"] == pytest.approx((0.5 + 2 / 6) / 2)
    with pytest.raises(ValueError):
        study.summary(labels(coarse), labels(fine), mask.astype(int))


def test_receipt_cannot_replace_training(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "indices", lambda: range(4, 6))
    monkeypatch.setattr(study.shims.rows, "verify", lambda b, s, m, p: shims.rows.score(p))
    template = dict(steps=18, admissible=True, credit=0.3)

    def fake(pool, builds, site, spec):
        return [dict(speed=[template] * 4, torque=[template] * 4) for b in builds]

    monkeypatch.setattr(shims.study, "measure", fake)
    keys = {}
    for i in study.indices():
        site = shims.sites()["train"][i]
        dest = tmp_path / "train" / f"site-{i:04d}.json.gz"
        request = dict(plan=study.schedule()["training"], seal=None, site=i)
        data = fake(None, set(shims.choices(site)), site, None)
        league.store(dest, dict(request=request, host=shims.study.identity(), data=data))
        keys[dest] = dest.read_bytes()
    report, _ = study.run(tmp_path, pool=True, reserve=1)
    assert report["primary"]["mean"] == 0
    assert report == study.run(tmp_path)[0]
    assert all(p.read_bytes() == k for p, k in keys.items())
    test = tmp_path / "resolution" / "site-0004.json.gz"
    changed = league.restore(test)
    test.unlink()
    changed["request"]["site"] = 0
    league.store(test, changed)
    with pytest.raises(ValueError, match="Mismatched"):
        study.run(tmp_path)


def test_checked_resolution_report():
    if not study.REPORT.exists():
        pytest.skip("Awaiting training-only resolution check")
    r = study.fit.read(study.REPORT)
    assert r["plan"] == study.schedule()
    assert r["torque"]["total"] == 128 * 24
    assert r["torque"]["physical"] == r["plan"]["launches"] // 2
    assert r["primary"] == r["torque"]["rate"]


def test_coarse_ids_and_resolution_ids_stay_paired():
    from nanollm.workshop import shim_archive as data

    paths = list(data.evidence_paths("resolution"))
    assert len(paths) == 128
    assert paths[0] == ("resolution", "site-0004.json.gz")
    assert paths[-1] == ("resolution", "site-0131.json.gz")
    assert set(paths).isdisjoint(data.evidence_paths("train"))
    train = set(data.evidence_paths("train"))
    assert all(("train", key) in train for _, key in paths)
    assert "resolution" not in data.SPLITS
