"""Full 1 fs grid and strict matched coverage on all three time steps."""

import pytest

from atompile import third_grid as g


def test_job_identity():
    assert g.settings()["order"] == ["5fs", "1.25fs", "1fs"]
    controls = g.jobs([g.REF], {})
    assert len(controls) == len(set(controls)) == 640
    words = [g.REF, "01" * 8, "10" * 8]
    previous = {k: 1 for k in controls[:449]}
    jobs = g.jobs(words, previous)
    assert len(jobs) == 1920 - 449 and not set(jobs) & set(previous)
    assert set(jobs) | set(previous) == set(g.jobs(words, {}))
    for args in (([], {}), (words * 2, {}), (words, {("2" * 16, 0, 1, "1fs"): 0})):
        with pytest.raises(ValueError):
            g.jobs(*args)


def test_exact_orientation_and_prior():
    sample = dict(key=["uniform", 127, 3, "1fs"], result={"status": "completed"})
    rows = [
        sample,
        dict(sample, key=["uniform", 127, 3, "2.5fs"]),
        dict(sample, key=["cold", 127, 3, "1fs"]),
    ]
    prior = g.reuse([g.REF], rows)
    assert list(prior) == [(g.REF, 127, 3, "1fs")]
    assert g.address(*next(iter(prior)))[1:4] == g.loads.CODE[-1]
    with pytest.raises(ValueError, match="Repeated"):
        g.reuse([g.REF], rows + [sample])
    for i, j, step in ((True, 0, "1fs"), (128, 0, "1fs"), (1, 5, "1fs"), (0, 0, "2.5fs")):
        with pytest.raises(ValueError):
            g.address(g.REF, i, j, step)


def test_every_disagreement_pattern_is_retained():
    code = g.loads.CODE
    sets = {s: [set(code) for j in range(5)] for s in g.ORDER}
    for i in range(8):
        for b, s in enumerate(g.ORDER):
            if not i & (1 << (2 - b)):
                sets[s][2].remove(code[i])
    doc, at, group = g.coverage(sets)
    assert doc["start_patterns"] == dict.fromkeys((f"{i:03b}" for i in range(8)), 1) | {"111": 121}
    assert doc["brake_patterns"]["111"] == 633
    assert doc["starts_lost"] == [6] and doc["earlier"] == 122
    assert doc["strict"] == len(group) == 121
    assert doc["at_step"] == dict.fromkeys(g.ORDER, 124)
    assert code[1] in at["1fs"] and code[1] not in group
    assert doc["complete"] == g.loads.mask(group)


def test_qualification_requires_the_earlier_gate_and_three_positive_changes():
    ratios = dict.fromkeys(g.ORDER, 0.001)
    assert g.qualify(True, 1, 2, ratios)
    for a, b, c in ((False, 1, 1), (True, 0, 1), (True, 1, 0)):
        assert not g.qualify(a, b, c, ratios)
    for k in g.ORDER:
        for value in (None, 0.0, -1e-8):
            assert not g.qualify(True, 1, 2, ratios | {k: value})
    with pytest.raises(ValueError):
        g.qualify(True, 1, 2, {"1fs": 0.2})
    with pytest.raises(ValueError):
        g.qualify(True, 1, 2, ratios | {"1fs": float("nan")})


def test_missing_and_duplicate_nomination():
    x = "0001000000000001"

    def make(keys):
        return dict(
            reference=g.REF,
            profiles={g.REF: {"robust": 81}, x: {}},
            joint=dict.fromkeys(keys, False),
            evaluation={k: {"joint": {"both": False}} for k in keys},
        )

    first = make(["learned", "search"])
    first.update(protocol=g.d.PIN, nominations=dict(learned=g.REF, search=x))
    last = make(["local", "league"])
    last.update(
        protocol=g.whole.e.PIN,
        nominations=dict(league={"wheel": x}, local=None),
        control_profile={"robust": 81},
    )
    last["evaluation"]["local"] = None
    roles = g.nominations(first, last)
    assert g.roster(roles) == [g.REF, x]
    assert roles["league"] == roles["search"] and roles["local"] is None
    last["joint"]["league"] = True
    with pytest.raises(ValueError):
        g.nominations(first, last)
