"""Round-trip scores, verify published choices, exercise failure and clipping costs."""

from copy import deepcopy

import numpy as np
import pytest

from nanollm.workshop import angle_transfer as a

m, c, t = a.m, a.c, a.metric


def eight_copies(prior):
    targets = {
        name: {k: dict(v, cost=v["cost"] * len(phases)) for k, v in prior["hindsight"].items()}
        for name, phases in t.GRIDS.items()
    }
    scores = {
        k: [[*v["cost"], sum(v["missed"]), sum(v["clipped"])] for _ in t.PHASES]
        for k, v in prior["results"].items()
    }
    return dict(id=prior["id"], frozen=prior["selected"], optima=targets, scores=scores)


@pytest.fixture(scope="module")
def original():
    return a.parents()


def test_synthetic_from_published_inputs(original):
    archive, previous = original
    rows = [eight_copies(k) for k in archive]
    result = a.grade(rows, archive, previous)
    frozen = result["frozen"]
    assert frozen["original"] == frozen["new"] == frozen["all"]
    assert len(frozen["all"]) == 22
    x = result["primary"]
    assert len(x["sites"]) == 32 and x["count"] == 480
    for phase in range(8):
        assert result["phases"][str(phase)]["mean"]["numerator"] * 7 == x["mean"]["numerator"]
    for k, q in result["optimization"].items():
        if k == "all":
            assert "reserved" not in q
        else:
            assert q["fit"]["results"] == q["reserved"]["results"]


def test_reject_missing_or_changed(original):
    old = original[0][0]
    baseline = eight_copies(old)
    blocked = a.old.teacher.excluded()
    name = old["selected"]["hindsight"]
    t.validate(baseline, old, blocked)
    for f in [
        lambda r: r["scores"].pop(name),
        lambda r: r["scores"][name].pop(),
        lambda r: r["scores"][name][4].__setitem__(0, 0),
        lambda r: r["scores"][name][7].__setitem__(0, float("nan")),
        lambda r: r["scores"][name][0].__setitem__(8, 2049),
        lambda r: r["optima"]["all"]["uniform"].update(word=name),
        lambda r: r["optima"]["double"]["period-four"].update(cost=0),
        lambda r: r["frozen"].update(base="0" * 16),
        lambda r: r.update(id=1),
    ]:
        q = deepcopy(baseline)
        f(q)
        with pytest.raises(ValueError):
            t.validate(q, old, blocked)
    with pytest.raises(ValueError):
        t.validate(baseline, old, {m.game.read(name)})
    with pytest.raises(ValueError):
        t.score([baseline], [old], blocked)


def test_clips_stops_and_overlap():
    x = np.ones((256, 36), dtype="<i4")
    x[0, 2] = c.MIN
    x[3, 5] = c.CLIP + 1
    x[4, 14] = -c.CLIP - 1
    x[5, 20] = c.MAX
    x[5, 21] = -c.MAX
    panel = c.Panel("test", ((),) * 256, x)
    for illegal in (False, True):
        v = a.column(panel, "0" * 16, {0} if illegal else set())
        for i in range(15):
            q = c.per_load(c.band(x.T, i).T, illegal)
            assert a.reduce_band(v, i) == [*q["cost"], sum(q["missed"]), sum(q["clipped"])]
    assert a.reduce_band(v, 0)[-2:] == a.reduce_band(v, 1)[-2:] == [1, 1]
    assert a.reduce_band(v, 2)[-2:] == [0, 1]
    with pytest.raises(ValueError):
        a.site_scores([panel] * 7, [], set(), False)


def test_outcomes_cannot_change(tmp_path, original):
    path = tmp_path / "scores.gz"
    rows = [eight_copies(original[0][0])]
    sha = a.write_outcomes(rows, False, path)
    assert a.write_outcomes(rows, True, path) == sha
    with pytest.raises(FileExistsError):
        a.write_outcomes(rows, False, path)
    with pytest.raises(ValueError):
        a.write_outcomes(rows * 2, True, path)


@pytest.mark.skipif(not a.REPORT.exists(), reason="Waiting for verified angle scores")
def test_complete():
    a.check(a.digest(m.PLAN), a.digest(m.TABLES))
