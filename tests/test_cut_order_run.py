"""Run the full search protocol against a tiny field supplying synthetic masks."""

import json

import pytest

from nanollm.workshop import cut_order as run

c = run.c


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "COUNT", 8)
    monkeypatch.setattr(c, "KEEP", 4)
    monkeypatch.setattr(c, "WIDTH", dict(screen=4, refine=2))
    monkeypatch.setattr(c, "PLAN", tmp_path / "plan.json")
    monkeypatch.setattr(c, "SELECTION", tmp_path / "report.json")
    monkeypatch.setattr(c, "RAW", tmp_path / "report.json.gz")
    panel = dict(
        rules=c.PIN,
        prior_words=1,
        rotations=1,
        common={},
        arms={
            k: dict(rows=[[c.s.name(i), i, i] for i in range(1, 9)], considered=8) for k in c.ARMS
        },
    )
    monkeypatch.setattr(run, "propose", lambda: panel)
    monkeypatch.setattr(run.search.m.f, "budget", lambda *args: None)
    monkeypatch.setattr(run.search.sim, "native", lambda: None)
    monkeypatch.setattr(run.search.x, "reference", lambda: None)
    monkeypatch.setattr(run.search.src, "load", lambda *args: None)
    monkeypatch.setattr(run.search.x, "reduce_fields", lambda src, a, b: a)
    monkeypatch.setattr(run.search, "controls", lambda names: {})
    actions = []

    def main(k, words, fields, workers, prior, reverse):
        assert k == 1 and fields == 2 and workers == 2
        actions.append((k, words[0], reverse))
        return [[w, c.s.Outcome((1 << c.s.number(w)) - 1, 0, "0" * 64).pack()] for w in words]

    def final(words, fields, prior, workers, reverse):
        assert fields == 1 and workers == 2
        actions.append((3, words[0], reverse))
        return [[w] + [c.s.Outcome(i, 0, "1" * 64).pack() for i in (1, 3)] for w in words]

    monkeypatch.setattr(run.search, "batch", main)
    monkeypatch.setattr(run.fine, "compute", final)
    root = tmp_path / "job"
    fields = tmp_path / "grid"
    fields.mkdir()
    run.plan(False)
    run.plan(True)
    pin = run.digest(c.PLAN)
    return root, pin, fields, actions


def test_rebuild_without_measurement_files(fake):
    root, pin, fields, actions = fake
    with pytest.raises(ValueError):
        run.identity("0" * 64)
    with pytest.raises((ValueError, FileNotFoundError)):
        run.measure("repeat", root, pin, fields, 2, 10)
    run.measure("measure", root, pin, fields, 2, 10)
    run.measure("measure", root, pin, fields, 2, 10)
    assert len(actions) == 12
    with pytest.raises(ValueError):
        run.archive("record", pin, root, 10)
    run.measure("repeat", root, pin, fields, 2, 10)
    assert len(actions) == 24
    for i in (0, 6):
        assert [(k, w, True) for k, w, r in actions[i : i + 6][::-1]] == actions[i + 12 : i + 18]
    base = run.archive("record", pin, root, 10)
    assert base == run.archive("verify", pin, root, 10)
    assert base == run.archive("check", pin, None, 10)
    assert base["launches"] == 6144
    with pytest.raises(ValueError):
        run.archive("record", pin, root, 10)
    file = root / "repeat" / "refine" / "neighbors" / "000.json"
    data = json.loads(file.read_bytes())
    data["rows"][0][-1][-1] = "9" * 64
    file.write_bytes(run.encode(data))
    with pytest.raises(ValueError):
        run.archive("verify", pin, root, 10)
    with pytest.raises(ValueError):
        run.measure("repeat", root, pin, fields, 2, 10)
    summary = json.loads(c.SELECTION.read_bytes())
    summary["launches"] -= 1
    c.SELECTION.write_bytes(run.encode(summary))
    with pytest.raises((ValueError, RuntimeError)):
        run.archive("check", pin, None, 10)


def test_isolate_trials(fake):
    root, pin, fields, _ = fake
    for work, w in ((root, -1), (root, 11), (root, True), (fields / "a", 1), (fields.parent, 2)):
        with pytest.raises(ValueError):
            run.measure("measure", work, pin, fields, w, 10)
    root.mkdir()
    (root / "measure").symlink_to(fields, target_is_directory=True)
    with pytest.raises(ValueError):
        run.measure("measure", root, pin, fields, 1, 10)
    assert list(fields.iterdir()) == []
    with pytest.raises(ValueError):
        run.plan(False)


def test_published_candidates():
    if not c.PLAN.is_file():
        pytest.skip("Waiting for drawing list")
    run.plan(True)
    plan = run.search.load(c.PLAN)
    panel = run.search.load(c.study.PLAN)
    old = run.search.load(c.study.OLD)
    prior = {c.cycle(w) for k in c.game.PARTS for p in old[k] for w in c.game.edits(p)}
    prior.update(c.cycle(w) for p in panel["drafts"] for w in c.game.edits(p))
    blocked = run.search.previous.excluded()
    for key in c.ARMS:
        group = c.words(plan, key)
        assert len({c.cycle(w) for w in group}) == c.COUNT
        assert not any(c.s.number(w) in blocked or c.cycle(w) in prior for w in group)
        values = plan["arms"][key]["rows"]
        if key != "random":
            assert all(v is not None for w, v, r in values)
        assert plan["arms"][key]["considered"] == values[-1][2]


def test_published_search():
    if not c.SELECTION.is_file():
        pytest.skip("Waiting for simulated launches")
    doc = run.archive("check", run.digest(c.PLAN), None, 10)
    assert doc["launches"] == doc["repeats"] == 835584
    assert set(doc["proposals"]) == set(c.FINAL)
