"""Keep the nominal shift, offsets, opening and sign paired across windows and steps."""

import pytest

from atompile import mount_window as m


def record(work=32.0):
    passed = work is not None
    return dict(
        ok=passed,
        work_eV=work or 0.0,
        first_failure=None if passed else 2,
        failed=[[], [] if passed else ["settled"], []],
        late=[1.0] * 3,
    )


def full():
    return {k: record() for k in m.REFERENCE}, {k: record() for k in m.TRIES}


def test_held_window_and_order():
    assert m.settings()["launches"] == len(set(m.TRIES)) == 768
    assert set(m.TRIES).isdisjoint(m.REFERENCE)
    assert m.SPANS == (80, 80.125, 80.25, 80.375, 80.5, 80.625, 80.75)
    assert all(m.template(k)[1] == "chosen" for k in m.TRIES)
    with pytest.raises(ValueError):
        m.template(m.REFERENCE[0])
    with pytest.raises(ValueError):
        m.template((*m.TRIES[0][:2], False, *m.TRIES[0][3:]))


def test_no_success_on_ties_or_work_alone():
    a, b = full()
    r = m.evaluate(a, b)
    assert not r["primary"]
    for k in m.TRIES:
        if k[1] == 80:
            b[k] = record(33.0)
    r = m.evaluate(a, b)
    assert not r["primary"]
    q = r["panels"]["all_three"]["wheels"][m.CHILD]
    assert q["change"] == 0 and q["work_change_eV_kDa"] > 0
    assert q["paired"]["shared_change_eV"] == 32.0
    assert q["paired"]["shared"] == 160
    assert q["proposed"]["both"] == list(range(16))
    assert r["panels"]["all_three"]["split_vs_parent"]["proposed"]["lead"] == 0


def test_shift_needs_all_starts_and_more_work():
    a, b = full()
    fail = m.CHILD, 80.75, 3, "cold_reverse", "5fs"
    a[fail] = record(None)
    r = m.evaluate(a, b)
    assert r["primary"]
    q = r["panels"]["all_three"]["wheels"][m.CHILD]
    assert q["proposed"]["count"] == 32 and q["original"]["count"] == 31
    assert q["original"]["passes"] == 159
    assert q["paired"]["gained"] == [[0.25, 3, "cold_reverse"]]
    assert r["failures"][0]["flags"] == "011"
    assert r["panels"]["last_two"]["wheels"][m.CHILD]["change"] == 0
    # Keep 32 starts while losing just enough work to erase the win.
    b[m.CHILD, 80.0, 7, "cold_forward", "0.625fs"] = record(0.0)
    r = m.evaluate(a, b)
    assert not r["primary"]
    assert r["panels"]["all_three"]["wheels"][m.CHILD]["work_change_eV_kDa"] == 0


def test_intermediate_success_cannot_replace_registration():
    a, b = full()
    a[m.CHILD, 80.75, 4, "cold_forward", "5fs"] = record(None)
    a[m.CHILD, 80.75, 5, "cold_reverse", "5fs"] = record(None)
    b[m.CHILD, 80.0, 5, "cold_reverse", "1.25fs"] = record(None)
    r = m.evaluate(a, b)
    q = r["panels"]["all_three"]["wheels"][m.CHILD]
    assert [q[k]["count"] for k in ("proposed", "intermediate", "original")] == [31, 32, 30]
    assert q["paired"]["lost"] == [[-0.25, 5, "cold_reverse"]]
    assert q["paired"]["shared"] == 157
    assert q["change"] == 1 and q["work_change_eV_kDa"] > 0 and not r["primary"]


def test_reuse_is_by_actual_spacing_not_relative_offset():
    a, b = full()
    b[m.CHILD, 80.375, 7, "cold_forward", "0.625fs"] = record(None)
    r = m.evaluate(a, b)
    q = r["panels"]["all_three"]["wheels"][m.CHILD]
    assert [q[k]["count"] for k in ("proposed", "intermediate", "original")] == [31] * 3
    assert q["paired"]["lost"] == [[0.125, 7, "cold_forward"]]
    assert q["paired"]["gained"] == [[-0.125, 7, "cold_forward"]]
    assert len(r["failures"]) == 1 and r["patterns"][m.CHILD] == {"110": 1, "111": 223}


def test_require_all_scores():
    a, b = full()
    with pytest.raises(ValueError):
        m.evaluate(a, {})
    with pytest.raises(ValueError):
        m.paired({}, {})
    key = m.TRIES[-1]
    b[key]["ok"] = False
    with pytest.raises(ValueError, match="zero"):
        m.evaluate(a, b)
    b[key] = record(float("nan"))
    with pytest.raises(ValueError):
        m.evaluate(a, b)
    with pytest.raises(ValueError):
        m.window({}, 80.75, 120000)
