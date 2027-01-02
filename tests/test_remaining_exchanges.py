"""Check the split, individual sign counts, first failures and motor admission."""

from copy import deepcopy

import pytest

from atompile import remaining_exchanges as x
from atompile.fetch import digest


@pytest.fixture(scope="module")
def panel():
    return x.prepare()


def expected(job, *, good=False, margin=0.1):
    passed = [k for k in x.SIGNS if good or k != "26+"]
    return dict(
        successes=len(passed),
        returned=8,
        valid=8,
        passed=good,
        both=good,
        margin_mdeg=margin if good else -margin,
        labels=passed,
        reasons=["pass" if k in passed else "high" for k in x.SIGNS],
        carbon_sha256=job["carbon_sha256"],
        mass_mDa=job["mass_mDa"],
    )


def test_plan(panel):
    plan, past, obs = panel
    assert len(obs) == 37 and len(plan["jobs"]) == 212 and len(plan["new"]) == 206
    assert sorted(set(plan["jobs"]) & set(obs)) == plan["earlier"]
    assert set(plan["measure"]) & set(obs) == set(x.CONTROLS)
    assert plan["repeat"] == plan["measure"][::-1]
    assert plan["states"] == 3536
    assert set(x.TEST_ORDER) == set(x.SIGNS) and x.TEST_ORDER[:2] == ("26+", "26-")
    older = x.s.read(x.s.SEARCH, past["search"], x.s.SIZE)
    for g in x.GROUPS:
        assert len(plan["predicted"][g]) == x.SIZES[g]
        assert plan["predicted"][g][:12] == older["panels"][g]["finalists"]
    if x.PLAN.is_file():
        x.checked(plan, digest(x.PLAN))
        with pytest.raises(ValueError):
            x.checked(dict(plan, measure=[]), digest(x.PLAN))


def test_selection(panel):
    plan, past, _ = panel
    jobs = plan["jobs"]
    cases = {k: expected(v) for k, v in jobs.items()}
    for k in plan["earlier"]:
        cases[k] = past["decision"]["by_design"][k]
    base = x.grade(plan, cases)
    assert not base["primary"] and base["selected"] is None
    assert base["new"]["seven"] == 206
    assert base["earlier"]["seven"] == 1
    assert base["new"]["until_failure"] == 206
    assert base["new"]["first_failure"] == {"26+": 206}
    assert base["earlier"]["returned"] == 47

    light = [k for k in plan["new"] if jobs[k]["group"] == "add-1"]
    heavy = next(k for k in plan["new"] if jobs[k]["group"] == "add-3")
    for k, margin in zip(light[:3] + [heavy], [0.02, 0.1, 0.1, 0.5], strict=True):
        cases[k] = expected(jobs[k], good=True, margin=margin)
    d = x.grade(plan, cases)
    assert d["primary"] and d["selected"] == light[1]
    assert d["all_eight"] == [light[1], light[2], light[0], heavy]
    assert d["all"]["complete"] == 4 and d["new"]["both"] == 4
    assert d["new"]["until_failure"] == 4 * 8 + 202
    group = d["groups"]["add-1"]
    assert group["ranks"]["attainable"]["41"]["complete"] == 3
    assert group["ranks"]["measured"][light[1]] == 1
    assert group["ranks"]["attainable"]["1"]["name"] == plan["predicted"]["add-1"][0]


def test_validation(panel):
    plan, _, _ = panel
    jobs = plan["jobs"]
    prev = {n: jobs[n] for n in plan["earlier"]}
    k = plan["earlier"][0]
    with pytest.raises(ValueError):
        x.partition(jobs, {})
    with pytest.raises(ValueError):
        x.partition(jobs, {**prev, k: dict(prev[k], net=99)})
    with pytest.raises(ValueError):
        x.partition(dict(jobs, unknown=jobs[k]), prev)
    example = expected(jobs[k], good=True)
    with pytest.raises(ValueError):
        x.count({k: dict(example, passed=False)}, [k])
    with pytest.raises(ValueError):
        x.order_diagnostics({k: example}, [k, k])
    with pytest.raises(ValueError):
        x.grade(plan, {k: example})


def test_controls(panel):
    plan, past, obs = panel
    measured = plan["measure"]
    dummy = {n: {} for n in measured}
    raw, d, r = (deepcopy(dummy) for _ in range(3))
    for k in x.CONTROLS:
        raw[k] = dict(obs[k], plan="b" * 64)
        d[k] = past["drawings"][k]
        r[k] = past["results"][k]
    x.controls(plan, past, obs, raw, d, r)
    for data in (raw, d, r):
        name = x.CONTROLS[1]
        old = data[name]
        data[name] = {**old, "different": 0}
        with pytest.raises(ValueError, match="control"):
            x.controls(plan, past, obs, raw, d, r)
        data[name] = old
    with pytest.raises(ValueError):
        x.controls(plan, past, obs, dummy, dummy, dummy)
    with pytest.raises(ValueError):
        x.controls(dict(plan, repeat=measured), past, obs, raw, d, r)


def test_recover(panel):
    if not x.RESULT.is_file():
        pytest.skip("Waiting for new loaded and released states")
    plan, prev, old = panel
    doc = x.s.read(x.RESULT, digest(x.RESULT), x.SIZE)
    raw = x.s.read(x.RAW, doc["raw"], x.LIMIT, True)
    assert doc["protocol"] == x.PIN and doc["plan"] == digest(x.PLAN)
    assert x.encode(x.compare(plan, prev, old, raw, doc["drawings"], doc["results"])) == x.encode(
        doc["decision"]
    )
