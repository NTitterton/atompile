"""Check the selection budget and independently recover all pilot signals."""

from pathlib import Path

import pytest

from nanollm.workshop import motion_search as study

s = study.rules


def test_recovered_estimates():
    q, known = study.inputs()
    assert study.header()["controls"] == known
    assert sum(q["budgets"]) == 7664
    actual = study.controls(known)
    reference = study.load(study.SHORT)["results"]["paired"]["both"]
    for name in known:
        v = actual[name]
        assert len(v) == 4
        assert s.summaries(v)["joint"] == reference["individual"][name]["estimated"]
        assert s.number(name) not in study.previous.excluded()
    assert len(s.initial(known, study.previous.excluded())) == 512


def test_small_tournament(monkeypatch):
    _, known = study.inputs()
    blocked = study.previous.excluded()
    monkeypatch.setattr(s, "BUDGET", (768, 96, 60, 48))
    monkeypatch.setattr(s, "ROUNDS", 1)
    monkeypatch.setattr(s, "PERIOD_KEEP", (32, 16, 8))
    population = {}
    history = []
    for i in range(5):
        if i == 0:
            words = s.initial(known, blocked)
        elif i == 1:
            words = s.children(population, i, blocked)
        else:
            words = s.reduce_pool(population, i - 1, known)
        records = [[w, s.Outcome(s.number(w), 0, "a" * 64).pack()] for w in words]
        history.append(records)
        batch = {w: [*population.get(w, ()), s.Outcome.unpack(a)] for w, a in records}
        if i > 1:
            population = batch
        else:
            population.update(batch)
    final, roles, rows = s.replay(history, known, blocked)
    assert population == final and set(roles.values()).isdisjoint(known)
    assert s.short(roles["period-four"])
    assert [v["entries"] for v in rows] == [512, 256, 96, 60, 48]
    history[-1].reverse()
    with pytest.raises(ValueError, match="sequence"):
        s.replay(history, known, blocked)


def test_no_redirects_or_missing_fields(tmp_path):
    assert study.path(tmp_path, "measure", 0) == tmp_path / "measure/000.json"
    with pytest.raises(ValueError):
        study.path(tmp_path, "repeat", 28)
    with pytest.raises(ValueError):
        study.generate(tmp_path, tmp_path, "measure", 3, 1)
    with pytest.raises(ValueError):
        study.collect(tmp_path)
    with pytest.raises(ValueError):
        study.raw(Path("configs/indexed-motion.json"), 30)


def test_finalists():
    if not study.OUT.exists():
        pytest.skip("Awaiting the search")
    report = study.selections(study.digest(study.OUT))
    assert report["estimates"] == 980992
    assert len(report["drawings"]) == 6
    assert len(report["final"]) == 48
