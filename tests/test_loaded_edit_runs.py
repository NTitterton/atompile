"""The static comparison uses every signed request and the exact previous controls."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from nanollm.workshop import loaded_edit as trial

q = trial.q


@pytest.fixture(scope="module")
def earlier():
    return trial.reference(q.settings()["sources"])


def vacant(earlier):
    _, doc = earlier
    seats = {
        trial.start(c): c["rigid"] for c in doc["cases"] if c["drawing"] in q.CONTROLS.values()
    }
    missing = dict.fromkeys(trial.scan.FIELDS)
    missing["reason"] = "no seat"
    seats.update({trial.start(c): missing for c in q.grid()})
    return seats


def test_rebuild_references(earlier):
    controls, doc = earlier
    assert q.old.coverage(controls[q.SIX])["usable"] == 29
    assert q.old.coverage(controls[q.UNIFORM])["usable"] == 32
    seats = vacant(earlier)
    rows = trial.check_seats(doc, seats)
    assert len(rows) == 64 and all(c["source_key"] is None for c in rows)
    seats[q.SIX, 0, 1] = {}
    with pytest.raises(ValueError, match="seat"):
        trial.check_seats(doc, seats)


def test_attempt_without_a_seat_counts_as_unusable(earlier):
    controls, reference = earlier
    cases = trial.check_seats(reference, vacant(earlier))
    drawings = trial.drawing_set(q.settings()["sources"], reference)
    doc = dict(cases=cases, drawings=drawings)
    empty = []
    for c in cases:
        row, raw = trial.original.forces.measure(
            None, None, q.FIVE, c["turn"], c["sign"], c["rigid"]
        )
        check = trial.original.forces.audit(None, None, row, raw)
        empty.append(dict(key=c["key"], record=row, check=check))
    rep = trial.report(doc, "a" * 64, empty, controls, None)
    assert rep["reused"] == 128 and rep["audited"] == 0
    assert rep["results"]["coverage"][q.FIVE]["status"] == {"no seat": 64}
    assert not rep["results"]["primary"] and not rep["results"]["secondary"]
    bad = deepcopy(empty)
    bad[0]["record"]["sign"] = True
    for x in (bad, empty[::-1], empty[:-1], empty + empty[:1]):
        with pytest.raises(ValueError):
            trial.report(doc, "a" * 64, x, controls, None)


def test_completed_comparison():
    if not q.REPORT.exists() and not q.RAW.exists():
        pytest.skip("Awaiting 64 measured positions")
    report = trial.collect(SimpleNamespace(plan=trial.digest(q.PLAN), stage="check"))
    assert report["measured"]["requests"] == report["repeated"] == 64
    assert report["reused"] == 128 and report["audited"] == report["rechecked"]
