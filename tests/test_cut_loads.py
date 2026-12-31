"""The weakest load count need not be the number of robust starts."""

import pytest

from atompile import cut_loads as g


def band(valid):
    def sample(i, step, key):
        ok = valid(i, step, key)
        x = 1 if step == g.PANELS[0] else 2
        return dict(
            ok=ok,
            passed=ok,
            blocked=False,
            status="completed",
            rejected=[] if ok else ["start"],
            mean_torque_pN_nm=i + 900,
            work_eV=2 * i + 1,
            supply_eV=12 + x * i,
            power_nW=3.4,
            uniform_eV=i,
        )

    return [
        {p: {k: sample(i, p, j) for j, k in enumerate(g.CODE)} for p in g.PANELS} for i in range(5)
    ]


def test_robustness_is_an_intersection():
    x = band(lambda i, p, k: k != i and (p == "5fs" or k != 127))
    out = g.rates(x)
    assert out["counts"] == [126] * 5 and out["floor"] == 126
    assert out["robust"] == 122
    assert int(out["masked"], 16) == (1 << 127) - 32
    assert out["nominal_only"] == [list(g.CODE[i]) for i in (0, 1, 3, 4)]
    assert out["lower_only"] == [list(g.CODE[i]) for i in (0, 1)]
    assert out["openings"] == list(range(1, 15))
    assert sum(v["count"] for v in out["failure_sets"]) == 128
    assert sum(out["by_drive"].values()) == 122
    with pytest.raises(ValueError):
        g.robust(x[:-1])
    del x[0]["5fs"][g.CODE[0]]
    with pytest.raises(ValueError):
        g.robust(x)


def test_matched_averages_use_the_same_starts():
    ref = band(lambda i, p, k: k < 4)
    alt = band(lambda i, p, k: k > 1 and k < 8)
    for run in alt:
        for s in run.values():
            s[g.CODE[4]]["mean_torque_pN_nm"] = 10000
            s[g.CODE[2]]["mean_torque_pN_nm"] += 2
    scores = g.compare(ref, alt)
    assert scores["matched"] == 2 and scores["change"] == 2
    assert len(scores["gained"]) == 4 and len(scores["lost"]) == 2
    assert scores["by_drive"]["torque"]["5fs"]["candidate"] is None
    for p, d in scores["matched_work"].items():
        assert d["change"]["mean_torque_pN_nm"] == 1
        assert d["candidate"]["samples"] == 10
        assert d["reference"]["work_fraction"] == pytest.approx(25 / (70 if p == "5fs" else 80))
        for i in g.STEPS:
            assert scores["matched_at"][i][p]["candidate"]["samples"] == 2
    no = g.compare(ref, band(lambda i, p, k: k == 18))
    assert not no["matched"] and no["matched_work"]["1.25fs"]["change"] is None
    with pytest.raises(ValueError):
        g.energy(ref, {g.CODE[17]}, "5fs", g.STEPS)


def test_control_detection_and_tie():
    ref = band(lambda i, p, k: k < 118)
    single = band(lambda i, p, k: k < 111)
    contender = band(lambda i, p, k: True)
    a, b, c, d = g.c.PREVIOUS, "0" * 16, "2" * 16, "1" * 16
    offers = dict(neighbors=c, random=d, singles=d, neighbors_unfiltered=c)
    panel = {a: ref, b: single, c: ref, d: contender}
    scores = g.report(panel, offers)
    assert scores["change"] == 0 and not scores["improved"]
    assert scores["versus_previous"][d]["change"] == 10
    panel[c] = contender
    assert g.report(panel, offers)["improved"]
    for other in ({**offers, "neighbors": a}, dict(neighbors=c, random=d)):
        with pytest.raises(ValueError):
            g.report(panel, other)
    panel[a] = single
    with pytest.raises(ValueError):
        g.report(panel, offers)


def test_codes():
    first, second = sorted([g.c.PREVIOUS, "0" * 16])
    names = [first, second, "3" * 16]
    tasks = g.groups(names)
    assert len(set(tasks)) == 384
    assert set(k[-1] for k in tasks) == {0, 1, 3, 4}
    for args in (names[::-1], names[:2], names + [second]):
        with pytest.raises(ValueError):
            g.groups(args)
    for k in [
        (1, 0, first, 0),
        ("5fs", True, first, 0),
        ("5fs", 0, first, False),
        ("5fs", 0, second, 2),
    ]:
        with pytest.raises(ValueError):
            g.keycheck(k)
