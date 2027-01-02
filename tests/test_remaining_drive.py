"""The motor nominee must come from the newly measured exchanges after all signed checks."""

from copy import deepcopy

import pytest

from atompile import remaining_drive as p
from scripts.workshop import remaining_drive as run

g = p.study


@pytest.fixture(scope="module")
def plan():
    table, _, _ = g.prepare()
    assert g.stamp(table) == run.digest(g.PLAN)
    return table


def entry(plan, winners):
    table = {}
    results = {}
    for name, job in plan["jobs"].items():
        passed = name in winners
        labels = [q for q in g.SIGNS if passed or q != "26-"]
        record = dict(
            valid=8, returned=8, successes=len(labels), passed=passed, mass_mDa=job["mass_mDa"]
        )
        table[name] = dict(
            **record,
            labels=labels,
            reasons=["pass" if q in labels else "low" for q in g.SIGNS],
            both=passed,
            margin_mdeg=0.75 if passed else -0.2,
            carbon_sha256=job["carbon_sha256"],
        )
        results[name] = dict(**record, fallback=False, nominal_pN_nm=1070)
    return dict(
        plan=g.stamp(plan),
        previous=plan["previous"],
        protocol=g.PIN,
        decision=g.grade(plan, table),
        results=results,
    )


def test_reject_old_pass_and_incomplete_new_trials(plan):
    old = set(plan["earlier"])
    with pytest.raises(ValueError, match="first complete pass"):
        p.panel(plan, entry(plan, old))
    name = plan["new"][0]
    doc = entry(plan, old | {name})
    ticket = p.panel(plan, doc)
    assert ticket["selected"] == name and ticket["measure"] == [name] and ticket["static"] == 8
    assert ticket["reference"] == p.REFERENCE and ticket["parent"] == p.s.START
    for field, value in [
        ("valid", 7),
        ("returned", 7),
        ("nominal_pN_nm", 1069),
        ("fallback", True),
    ]:
        altered = deepcopy(doc)
        altered["results"][name][field] = value
        with pytest.raises(ValueError):
            p.panel(plan, altered)


def test_only_the_first_selection(plan):
    first, second = plan["new"][:2]
    doc = entry(plan, {first, second})
    expected = min([first, second], key=lambda k: (plan["jobs"][k]["mass_mDa"], k))
    assert p.panel(plan, doc)["selected"] == expected
    doc["decision"]["selected"] = second if expected == first else first
    with pytest.raises(ValueError):
        p.panel(plan, doc)


def test_reference_and_source(plan):
    cfg = p.settings()
    pin = cfg["sources"][str(p.fixture.prior.OUT)]
    _, body, report, values = run.earlier.baseline(False, cfg, pin)
    assert body["name"] == p.REFERENCE and report["joint_pass"] and len(values) == 32
    if g.RESULT.is_file():
        doc = p.s.read(g.RESULT, run.digest(g.RESULT), g.SIZE)
        if doc["decision"]["primary"]:
            assert p.panel(plan, doc)["selected"] == doc["decision"]["selected"]
        else:
            assert not p.OUT.exists() and not p.RAW.exists()
            with pytest.raises(ValueError, match="first complete pass"):
                run.verify_forces(run.digest(g.RESULT))


def test_replay_end_to_end():
    if not p.OUT.exists() and not p.RAW.exists():
        pytest.skip("Conditional on a static success")
    doc = p.fixture.light.read(p.OUT, run.digest(p.OUT))
    assert doc["recorded"] == doc["repeated"] == 64
    assert doc["reused"] == 64 and p.REFERENCE not in doc["results"]
    run.main(
        [
            "check",
            "--source",
            doc["source"],
            "--reference",
            doc["reference"],
            "--sha256",
            run.digest(p.OUT),
        ]
    )
