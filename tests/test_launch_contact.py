"""The direct trial must respect the filed repairs, shared launches and motor split."""

from __future__ import annotations

from copy import deepcopy

import pytest

from nanollm.workshop import launch_contact as direct

grade = direct.grade
fine = grade.fine
old = grade.old


def requests():
    a, b = fine.FIRST, fine.REFERENCE
    prior = "0000000000100000"
    e = fine.g.edits(a)
    return [dict(draft=a, table=e[7], ensemble=e[23]), dict(draft=b, table=prior, ensemble=prior)]


def dummy(n, offset=0):
    def launch(j):
        good = (j - offset) % 128 < n
        return dict(
            ok=good,
            passed=good,
            blocked=False,
            supply_eV=13,
            mean_torque_pN_nm=920 + j,
            power_nW=0.25,
            status="done",
            rejected=[],
        )

    return {grade.motion.pilot.start(j): launch(j) for j in range(128)}


def inputs():
    cases = requests()
    a, b = cases
    names = [a["draft"], a["table"], a["ensemble"], b["draft"], b["table"]]
    data = {
        w: {"5fs": dummy(n), "1.25fs": dummy(n, h)}
        for w, n, h in zip(names, [100, 110, 103, 111, 109], [0, 4, 5, 0, 0], strict=True)
    }
    guesses = {
        w: tuple(fine.s.Outcome((1 << 101) - 1, 0, "a" * 64) for _ in range(2)) for w in names
    }
    return cases, data, guesses


def test_order_and_deduplication(tmp_path, monkeypatch):
    cases = requests()
    cases_all = [cases[0]] + [None] * (fine.EXAMPLE - 1) + [cases[1]]
    assert grade.targets(cases_all) == cases
    take = grade.split(cases, [fine.REFERENCE], [cases[1]["table"]])
    words = take["fresh"]
    assert take["control"] == [fine.REFERENCE] and take["nominees"] == [cases[1]["table"]]
    assert words == sorted(cases[0].values())
    with pytest.raises(ValueError):
        grade.split(cases, [fine.REFERENCE, cases[0]["ensemble"]], [])
    with pytest.raises(ValueError):
        grade.targets(cases_all[::-1])
    with pytest.raises(ValueError):
        grade.validate([cases[0], dict(cases[1], ensemble="3" * 16)])
    with pytest.raises(ValueError):
        direct.order(words[::-1], "measure")
    with pytest.raises(ValueError):
        direct.order(words, "unknown")
    calls = []

    def visit(root, phase, key, stamp, reserve):
        calls.append((phase, key))
        direct.m.path(root, phase, key).touch(exist_ok=False)
        return 1

    monkeypatch.setattr(direct.m, "visit", visit)
    monkeypatch.setattr(direct, "prepare", lambda *args: dict(names=words))
    with pytest.raises(ValueError):
        direct.run("repeat", tmp_path, None, None, 1, 1)
    for step in direct.m.PHASES:
        direct.run(step, tmp_path, None, None, 1, 1)
    a, b = ([k for p, k in calls if p == phase] for phase in direct.m.PHASES)
    assert a == b[::-1] and len(a) == 96 and set(a) == set(old.cases(words))
    assert all(u[1:] == v[1:] and u[0] != v[0] for u, v in zip(a[::2], a[1::2], strict=True))


def test_two_questions_never_pool():
    cases, values, hats = inputs()
    data = grade.report(cases, values, hats)
    main = data["trials"]["first"]
    assert main["observed"]["5fs"]["methods"]["ensemble"]["change"] == 3
    both = main["observed"]["both"]["methods"]
    assert (both["ensemble"]["change"], both["ensemble"]["gain"]) == (-2, 0)
    assert both["table"]["change"] == 6
    assert (both["table"]["added"], both["table"]["lost"]) == (10, 4)
    paired = main["performance"]["table"]["both"]
    assert paired["matched"] == 96 and paired["reference_pN_nm"]["lower"] == 971.5
    assert paired["change_pN_nm"]["lower"] == 0
    assert data["starts"]["total"] == 128 * 5
    errors = data["estimate_errors"][cases[0]["table"]]["both"]
    assert errors == dict(
        total=128, measured=106, estimated=101, both=97, false_pass=4, false_reject=9, neither=18
    )
    assert data["trials"]["example"]["observed"]["both"]["methods"]["table"]["change"] == -2
    assert (
        data["trials"]["example"]["performance"]["table"]
        == data["trials"]["example"]["performance"]["ensemble"]
    )


def test_missing_shifted_or_unpaired():
    cases, tables, hat = inputs()
    with pytest.raises(ValueError):
        grade.report(cases, tables, {})
    with pytest.raises(ValueError):
        grade.report(cases, {**tables, "extra": None}, hat)
    bad = deepcopy(tables)
    bad[fine.REFERENCE]["5fs"] = dummy(110)
    with pytest.raises(ValueError, match="uniform"):
        grade.report(cases, bad, hat)
    corrupted = deepcopy(tables)
    corrupted[fine.REFERENCE]["5fs"].popitem()
    with pytest.raises(ValueError, match="start"):
        grade.report(cases, corrupted, hat)
    with pytest.raises(ValueError):
        direct.earlier(direct.m.REPORT, direct.m.LAUNCHES, "f" * 64)


def test_published_controls():
    if not direct.m.REPORT.is_file():
        pytest.skip("Need the original control")
    pin = direct.previous.CONTROL
    assert direct.earlier(direct.m.REPORT, direct.m.LAUNCHES, pin)["report"] == pin
    tables = direct.reuse(dict(assignments=dict(control=[fine.REFERENCE], nominees=[])))
    bits = grade.panel_masks(tables)
    assert (bits["5fs"][fine.REFERENCE] & bits["1.25fs"][fine.REFERENCE]).bit_count() == 111


def test_filed_direct_launches():
    if not direct.OUT.is_file():
        pytest.skip("Wait for the precommitted contact tests")
    result = direct.archive(
        "check",
        None,
        direct.digest(direct.io.PICKS),
        direct.digest(direct.previous.SUMMARY),
        direct.digest(direct.fine.OUT),
        0,
    )
    assert result["recorded"] == result["repeated"] == 256 * len(result["names"])
    assert result["reused"] >= 256
    assert result["recorded"] + result["reused"] == len(result["drawings"]) * 256
