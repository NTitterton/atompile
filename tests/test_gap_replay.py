"""Exercise the four repair shortlists without using prospective force outcomes."""

import json
from copy import deepcopy

import pytest

from atompile import gap_replay as r
from atompile.fetch import digest

m, s = r.m, r.s


def proposal():
    search = json.loads(s.SEARCH.read_bytes())
    questions = json.loads(s.QUESTIONS.read_bytes())
    panel = questions["panel"]
    names = [c["name"] for c in panel["cases"]]
    forecasts = dict(
        names=names,
        signs=list(s.e.TAGS),
        probabilities={k: [[0.5] * 8 for _ in names] for k in m.contest.m.FORECASTS},
    )
    summary = m.contest.nominations(panel, forecasts)
    votes = dict(cases=len(names), unique=len(set(panel["index"])), **summary, forecasts=forecasts)
    d = dict(search=search, votes=votes, questions=questions)
    d["forces"] = dict(**r.nominees(d), decision=dict(selected=None))
    return d


def test_election():
    data = proposal()
    r.election(data)
    assert len(data["votes"]["jobs"]) == 4 and len(r.nominees(data)["jobs"]) == 34
    assert len(list(m.cases(data["questions"]))) == 48
    assert len(list(m.tickets(data["votes"]))) == 20
    assert len(list(m.forecasts(data["votes"]))) == 1536
    assert r.dimensions(data) == m.sizes(34, False)
    x = deepcopy(data)
    x["forces"]["decision"]["selected"] = x["forces"]["complete"][0]
    assert r.dimensions(x) == m.sizes(34, True)
    x = deepcopy(data)
    x["votes"]["tickets"]["restore"]["league"] = "invalid"
    with pytest.raises(ValueError):
        r.election(x)
    x = deepcopy(data)
    x["questions"]["panel"]["index"][-1] = 198
    with pytest.raises(ValueError):
        r.election(x)
    data["forces"]["jobs"].popitem()
    with pytest.raises(ValueError):
        r.election(data)


def test_parent():
    d = dict(parents=json.loads(s.s.RESULT.read_bytes()))
    k = r.calibration(d)
    assert len(k["angles_mdeg"]) == 8 and k["angles_mdeg"]["26-"] > 40
    d["parents"]["results"][s.START]["directions"]["26-"]["along_mdeg"] = 39
    with pytest.raises(ValueError):
        r.calibration(d)


def test_published_ballot():
    if not s.CHOICES.exists():
        pytest.skip("Waiting for the published ballot")
    v = json.loads(s.CHOICES.read_bytes())
    x = json.loads(s.QUESTIONS.read_bytes())
    z = json.loads(m.contest.CONTROL.read_bytes())
    r.ballots(x, digest(s.QUESTIONS), v, z)
    assert len(set(x["panel"]["index"])) == 43
    v["forecasts"]["probabilities"]["league"][0][0] = 42
    with pytest.raises(ValueError):
        r.ballots(x, digest(s.QUESTIONS), v, z)
