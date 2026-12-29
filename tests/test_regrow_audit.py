"""Recover both original, known failures and their complete independent audits."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def lab():
    with pytest.MonkeyPatch.context() as helper:
        helper.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import check_regrow

        return check_regrow


@pytest.fixture(scope="module")
def reference(lab):
    r = lab.r
    starts = r.read(r.ROOT)["starts"]
    reference = r.read(lab.base.LIGHTER)
    prior = r.read(Path("reports/lighter-response-audit.json"))
    cfg, _ = lab.c.inputs()
    assert reference["solver"] == lab.c.header(lab.experiment.old.LIBRARY)
    finalists = {
        p["carbon_sha256"]: dict(source=k, body=p, policies=["first"]) for k, p in starts.items()
    }
    lineup = lab.experiment.inventory(dict(finalists=finalists))
    answers = {}
    frames = {}
    for uid, v in lineup.items():
        name = v["source"]
        assert v["changed"] == 0
        answers[uid] = dict(failure=None, readings=reference["readings"][name])
        frames[uid] = [
            {k: x for k, x in p.items() if k != "body"}
            for p in prior["points"]
            if p["body"] == name
        ]
    return cfg, lineup, answers, frames


def mock(lab, reference):
    cfg, lineup, answers, frames = reference
    args = SimpleNamespace(choices="a", replay="b", loads="c")
    out = lab.experiment.summary(cfg, dict(drawings=lineup), answers)
    return args, out, deepcopy(frames)


def test_two_failures(lab, reference):
    args, out, frames = mock(lab, reference)
    assert all(r["status"] == "failed" for r in out["judgments"].values())
    audit = lab.record(args, out, frames)
    assert audit["points"] == 18
    assert audit["atom_records"] == 9 * (9134 + 9177)
    assert audit["maximum_fd_error_pN_nm"] < 0.07


def test_bad_observations(lab, reference):
    cfg, lineup, answers, _ = reference
    alt = deepcopy(answers)
    first = next(iter(alt.values()))
    first["readings"][1]["angle_mdeg"] -= 1
    with pytest.raises(ValueError, match="Reference"):
        lab.experiment.summary(cfg, dict(drawings=lineup), alt)
    for k in (
        "absolute_error_pN_nm",
        "angle_mdeg",
        "sites",
        "potential_drop_eV",
        "force_error_eV_A",
    ):
        a, data, f = mock(lab, reference)
        next(iter(f.values()))[1][k] += 1
        with pytest.raises(ValueError):
            lab.record(a, data, f)


def test_missing_last(lab, reference):
    args, out, frames = mock(lab, reference)
    next(iter(frames.values())).pop()
    with pytest.raises(ValueError):
        lab.record(args, out, frames)


def test_unsupported_roster(lab):
    a = lab.experiment
    body = next(iter(lab.r.read(lab.r.ROOT)["starts"].values()))
    with pytest.raises(ValueError, match="Mass"):
        a.inventory(dict(finalists={"fake": dict(body=body, source=lab.r.m.STARTS[0])}))
    with pytest.raises(ValueError):
        a.inventory(dict(finalists={}))
