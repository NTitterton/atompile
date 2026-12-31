"""Recheck every launch resolution on unchanged paths, including losing edits."""

import pytest

from nanollm.workshop import repair_checks as r

a, x = r.assess, r.x


def test_intersection_of_starts_not_counts():
    draft = r.FIRST
    names = [draft]
    ongoing = x.Route(draft, draft)
    route = []
    observed = {draft: x.s.Outcome(0, 0, "a" * 64)}
    for j in range(3):
        move = ongoing.propose(list(range(48)), x.Exclusions(frozenset(), frozenset()))
        name = move["target"]
        names.append(name)
        observed[name] = x.s.Outcome(2 ** (j + 1) - 1, 0, "b" * 64)
        ongoing, report = ongoing.apply(move, observed)
        route.append(dict(**move, **report, installed=ongoing.current))
    paths = {k: [route] for k in x.REPLAY}
    panel = ([draft], paths, {k: v.passed for k, v in observed.items()})
    left = dict(zip(names, [1, 3, 7, 15], strict=True))
    right = dict(zip(names, [1, 6, 14, 240], strict=True))
    result = a.compare(panel, {"5fs": left, "1.25fs": right}, small=True)
    assert result["starts"] == 512
    assert result["disagreements"] == 12
    for key in a.PHASES:
        assert result["results"][key]["rounds"][-1]["policies"]["league"]["gain"]["total"] == 3
    both = result["results"]["both"]
    assert both["rounds"][-1]["policies"]["league"]["gain"]["total"] == -1
    assert both["details"]["league"][0][-1]["installed"] == names[-1]
    assert both["details"]["league"][0][-1]["accepted"]
    assert not both["details"]["league"][0][-1]["preferred"]
    with pytest.raises(ValueError):
        a.compare(panel, {"5fs": left, "1.25fs": {}}, small=True)


def test_replay_sizes():
    names = [x.s.name(i) for i in range(r.MAX)]
    assert len(r.summary(names)) == 224
    for n in [0, 255]:
        with pytest.raises(ValueError):
            r.summary(names[:n])
    with pytest.raises(ValueError):
        r.summary(names[::-1])
    for n in [1, 11, 0]:
        with pytest.raises(ValueError):
            r.tasks(names[:n], False)
    for n in range(2, 11):
        one = r.tasks(names[:n], False)
        assert len(set(one)) == 32 * n
        assert r.tasks(names[:n], True) == one[::-1]


def test_forecast_inputs():
    item = x.s.Outcome
    words = ["0" * 16, r.FIRST]
    pairs = {w: (item(3, 0, "c" * 64), item(6, 0, "d" * 64)) for w in words}
    stages = a.predicted(pairs, words)
    assert tuple(stages) == a.PHASES
    assert stages["5fs"] == dict.fromkeys(words, 3)
    assert stages["1.25fs"] == dict.fromkeys(words, 6)
    for bad in ([], words[::-1], words[:1], words + words):
        with pytest.raises(ValueError):
            a.predicted(pairs, bad)
    pairs[r.FIRST] = (None, None)
    with pytest.raises(ValueError):
        a.predicted(pairs, words)


def test_fresh_directories(tmp_path):
    assert r.require(tmp_path, "repeat", 2)
    for n in (False, 0, 11):
        with pytest.raises(ValueError):
            r.require(tmp_path, "measure", n)
    (tmp_path / "measure").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        r.require(tmp_path, "repeat", 2)
    with pytest.raises(ValueError):
        r.destination(tmp_path / "check.json", "check")
    with pytest.raises(ValueError):
        r.estimates({}, None)


def test_agenda():
    if not r.grade.score.OUT.exists():
        pytest.skip("The choices and trials have to come first")
    pin = r.t.pin(r.grade.score.OUT)
    full, record, _ = r.steps(pin)
    part, header = r.forces(pin, False)
    assert record["names"] == sorted(full[2]) and len(full[0]) == 128
    assert part[0] == [r.FIRST]
    assert set(header["names"]) <= set(record["names"])
    assert len(part[2]) == len(header["drawings"]) <= 10
    assert len(r.tasks(header["names"], True)) == 32 * len(part[2])


def test_saved_estimates():
    if not r.STEPS.exists():
        pytest.skip("Waiting for both field passes")
    doc, rows = r.archive_fields("check", None, r.t.pin(r.grade.score.OUT), None)
    assert doc["recorded"] == doc["repeated"] == len(rows) * 256
    assert all(row["drafts"] == 128 for row in doc["results"].values())


def test_saved_direct():
    if not r.FORCES.exists():
        pytest.skip("Waiting for both direct passes")
    doc = r.archive_forces("check", None, r.t.pin(r.grade.score.OUT), None, r.t.pin(r.STEPS))
    assert doc["recorded"] == doc["repeated"] == len(doc["names"]) * 256
    assert doc["predicted"]["starts"] == doc["actual"]["starts"]
    assert doc["actual"]["results"]["both"]["drafts"] == 1
