"""Regrade the original responses with synthetic tickets. Never solve a descendant."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from atompile import evolved_loads as grade
from atompile.fetch import digest

e = grade.e


@pytest.fixture()
def history(monkeypatch):
    name = "reports/four-cuts.json"
    data = e.read(Path(name), e.plan()["sources"][name], 12_000_000)
    original = e.stock()
    # The historical starts cannot enter the real event. Remove the entire
    # exclusion list ONLY in this fixture to test grading on actual measurements.
    stock = replace(original, covered=frozenset())
    monkeypatch.setattr(e, "stock", lambda: stock)
    jobs, drawings, results, tickets = {}, {}, {}, {}
    for root in e.STARTS:
        d = data["drawings"][root]
        r = data["results"][root]
        prior = stock.roots[root]
        x = grade.vote.p.features(e.MASS, e.cut.TORQUE, e.estimates(stock.features, prior["k_A2"]))
        extra = stock.witness(d["removed"])
        assert len(extra) == 24 and not original.witness(d["removed"])
        jobs[root] = dict(
            name=root,
            carbon_sha256=d["carbon_sha256"],
            caps=d["caps"],
            margin=prior["margin"],
            novel=extra,
            inputs=x,
            center_change_A=d["center_change_A"],
            k_A2=prior["k_A2"],
        )
        drawings[root] = dict(d, novel=extra)
        results[root] = r
        tickets[root] = dict.fromkeys(e.METHODS, root)
    picks = dict(jobs=jobs, tickets=tickets)
    return picks, drawings, results, data, original


def test_score_and_grouping(history):
    picks, d, r, *_ = history
    out = grade.grade(picks, d, r)
    assert not out["primary"]
    assert out["difference"] == [0, 0, 0, 0] and out["same"] == 4
    assert out["directions"] == 32 and out["distinct"] == 4
    assert out["scores"]["league"]["signed"] == 22
    assert out["scores"]["league"]["valid"] == 31
    assert out["scores"]["league"]["returned"] == 30
    assert out["causes"]["invalid"] == 1
    assert all(len(v) == 7 for v in out["by_design"].values())
    assert not out["all_eight"]
    one, two = e.STARTS[:2]
    picks["tickets"][one]["league"] = two
    out = grade.grade(picks, d, r)
    assert out["contrast"] == 2 and out["difference"] == [2, 0, 0, 0]
    assert out["scores"]["league"]["distinct"] == 3 and out["same"] == 3
    assert len(out["by_design"][two]) == 8
    win = deepcopy(r[two])
    for x in win["directions"].values():
        x.update(valid=True, passed=True, returns=True, along_mdeg=35.0, status="resolved")
    win.update(valid=8, successes=8, returned=8, passed=True, maximum_mdeg=35.0, margin_mdeg=5.0)
    out = grade.grade(picks, d, {**r, two: win})
    assert (
        out["primary"] and out["all_eight"] == [two] and out["scores"]["league"]["all_eight"] == 2
    )


def test_all_original_states_replay(history):
    pytest.importorskip("scipy")
    from scripts.workshop import evolved_loads as run

    picks, d, r, reference, stock = history
    settings = run.trial.settings()
    profiles = {
        k: dict(
            mass_mDa=e.MASS,
            follower_atoms=d[k]["follower_atoms"],
            fallback=False,
            estimates=run.trial.score.estimates(stock.features, job),
        )
        for k, job in picks["jobs"].items()
    }
    info = dict(
        profiles=profiles,
        drawings=d,
        jobs=picks["jobs"],
        fields=settings["fields"],
        limits=settings["limits"],
    )
    archive = Path("reports/four-cuts.json.gz")
    assert digest(archive) == reference["raw"]
    rows = run.op.archive(archive, None, False)
    selected = {k: rows[k] for k in e.STARTS}
    replay = run.evaluate(picks, info, selected, reference["picks"])
    assert e.encode(replay["results"]) == e.encode(r)
    stopped = selected[e.STARTS[0]]["loads"]["26+"]
    assert stopped["record"] is None and stopped["release"] is None
    assert replay["states"] == 4 * 17 - 2
    assert replay["decision"]["directions"] == 32
    with pytest.raises(ValueError):
        run.evaluate(picks, info, selected, "different")
    del selected[e.STARTS[0]]
    with pytest.raises(ValueError):
        run.evaluate(picks, info, selected, reference["picks"])


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "unknown",
        "ticket",
        "alias",
        "formula",
        "hash",
        "exposure",
        "empty",
        "caps",
        "angle",
        "validity",
        "status",
        "sign",
        "unassigned",
        "arm",
        "fallback",
        "displacement",
    ],
)
def test_do_not_waive_rules(issue, history):
    picks, d, r, *_ = history
    a, b = e.STARTS[:2]
    job = picks["jobs"][a]
    ticket = picks["tickets"][a]
    if issue == "missing":
        del r[a]
    elif issue == "unknown":
        r["other"] = r[a]
    elif issue == "ticket":
        del ticket["fixed"]
    elif issue == "alias":
        job["carbon_sha256"] = d[b]["carbon_sha256"]
    elif issue == "formula":
        d[a]["mass_mDa"] += 1
    elif issue == "hash":
        d[a]["removed"] = d[b]["removed"]
    elif issue == "exposure":
        d[a]["novel"] = job["novel"] = [1]
    elif issue == "empty":
        d[a]["novel"] = job["novel"] = []
    elif issue == "caps":
        job["caps"] -= 1
    elif issue == "angle":
        job["inputs"]["estimate_udeg"][2] += 100
    elif issue == "validity":
        r[a]["valid"] += 1
    elif issue == "status":
        r[a]["directions"]["04+"]["status"] = "ambiguous"
    elif issue == "sign":
        r[a]["directions"]["04+"]["load"] = -1070
    elif issue == "unassigned":
        picks["tickets"][a] = dict.fromkeys(e.METHODS, b)
    elif issue == "arm":
        ticket["margin"] = b
    elif issue == "fallback":
        r[a]["fallback"] = True
    elif issue == "displacement":
        job["center_change_A"] += 0.05
    with pytest.raises(ValueError):
        grade.grade(picks, d, r)


@pytest.mark.skipif(not e.RESULT.is_file(), reason="Await the two Evolving Paths force traversals")
def test_published_force_panel():
    doc = e.read(e.RESULT, digest(e.RESULT), 4_000_000)
    _, vote = grade.vote.locked(doc["questions"], doc["choices"])
    assert e.encode(grade.grade(vote, doc["drawings"], doc["results"])) == e.encode(doc["decision"])
