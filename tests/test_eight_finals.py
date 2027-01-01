"""Engineering submissions can include a repeated wheel or any full balanced pattern."""

from pathlib import Path

import pytest

from nanollm.workshop import eight_finals as z

g = z.g
zero = g.d.REFERENCE
other = "1230123123231012"


def report(a, b):
    doc = dict(nominations={}, terminal={}, individual={"fine": {}}, direct=sorted({a, b} - {None}))
    for arm, w in zip(g.results.ENGINEERING, (a, b), strict=True):
        doc["terminal"][arm] = dict(invalid=0 if w else 120)
        doc["individual"]["fine"][arm] = [dict(robust=25)] * 120
        doc["nominations"][arm] = (
            dict(wheel=w, indices=[0, 7], candidates=7, result=dict(robust=25)) if w else None
        )
    return doc


@pytest.mark.parametrize(
    "a,b,n",
    [(zero, other, 2), (other, other, 1), (zero, zero, 1), (None, other, 1), (None, None, 0)],
)
def test_direct_includes_repeating_gear_if_selected(a, b, n):
    names = g.roster(report(a, b))
    assert len(names) == n
    out = g.keys(names)
    assert len(set(out)) == len(out) == 160 * n
    assert sum(k[-1] == 2 for k in out) == n * 32
    if zero in (a, b):
        assert any(k[2] == zero for k in out)
    assert set(k[2] for k in out) == set(names)
    for key in out:
        g.loads.keycheck(key, nominal=True)


def test_no_unreported_or_corrupted_entry():
    doc = report(zero, other)
    doc["direct"] = [other]
    with pytest.raises(ValueError):
        g.roster(doc)
    doc = report(None, other)
    doc["terminal"]["league"]["invalid"] = 119
    with pytest.raises(ValueError):
        g.roster(doc)
    doc = report(other, zero)
    doc["nominations"]["league"]["indices"] = [7, 7]
    with pytest.raises(ValueError):
        g.roster(doc)
    for names in ([other, zero], [other, other], ["0" * 15], ["9" * 16], [zero, "1" * 16, other]):
        with pytest.raises(ValueError):
            g.keys(names)


def test_work_folders(tmp_path):
    assert z.collect(tmp_path, {"names": []}) == []
    assert g.join({}, [], {}) == {}
    with pytest.raises(ValueError):
        g.join({}, [{}], {})
    jobs = g.keys([zero, other])
    for phase in z.PHASES:
        for k in jobs:
            path = z.destination(tmp_path, phase, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        z.inventory(tmp_path, phase, jobs)
        (tmp_path / "outside" / phase / "unregistered").touch()
        with pytest.raises(ValueError):
            z.inventory(tmp_path, phase, jobs)
    for n in (-1, True, 13):
        with pytest.raises(ValueError):
            z.run("measure", "a" * 64, Path("unused"), n, 12)
