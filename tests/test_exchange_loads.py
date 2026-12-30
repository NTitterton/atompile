"""Physical completeness and stop semantics for portable flexible exchange games."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import exchange_loads as d


def test_incomplete_atomic_prefix():
    data = np.zeros((3, 6), dtype="<f8").tobytes()
    sha = hashlib.sha256(data).hexdigest()
    t = dict(id="k", sites=3, arcs=[0, 4], failure="stopped")
    row = dict(step="zero", state_sha256=sha, data=data)
    edit = dict(trial="k", partial=[row], prefix_sha256=[sha])
    ((name, record),) = d.partial_states(t, edit)
    assert name == "zero" and record.shape == (3, 6) and not record.flags.writeable
    for one in [dict(step="4.1000"), dict(data=data[:-1]), dict(state_sha256="0" * 64)]:
        with pytest.raises(ValueError):
            list(d.partial_states(t, dict(edit, partial=[row | one])))
    with pytest.raises(ValueError):
        list(d.partial_states(dict(t, failure=None), edit))
    with pytest.raises(ValueError):
        list(d.partial_states(t, dict(edit, prefix_sha256=[])))


def test_endpoint_total(monkeypatch):
    cnt = {"trials": {"direct": 2}, "readings": {"direct": 34}}
    dataset = SimpleNamespace(counts=cnt)
    v = dict(
        id="a",
        study="direct",
        fixture="local",
        planned=17,
        saved=17,
        arcs=[1, 5],
        offset=0,
        stops_json="{}",
        failure=None,
    )
    series = [v, dict(v, id="b", offset=17)]
    monkeypatch.setattr(d, "rows", lambda *args: iter(series))
    assert len(list(d.trials(dataset))) == 2
    for change in [
        dict(offset=15),
        dict(saved=16),
        dict(id="a"),
        dict(arcs=[0, 2]),
        dict(planned=18),
    ]:
        series[1] = dict(v, id="b", offset=17) | change
        with pytest.raises(ValueError):
            list(d.trials(dataset))
    assert d.measurement(dict(v, saved=0, failure="stopped"), []) == (None, None)


def test_six_parent_coverage(monkeypatch):
    counts = dict(
        rotors=dict(geometry=3),
        games=dict(test=6),
        decisions=dict(test=6),
        coefficients=dict(train=1),
        nominations=dict(test=36),
        edits=dict(test=10),
        rules=dict(settings=1),
        trials=dict(direct=16),
        readings=dict(direct=270),
        states=dict(direct=270),
    )
    monkeypatch.setattr(d, "Snapshot", lambda *args, **kw: SimpleNamespace(counts=counts))
    assert d.evidence(sha256="c" * 64).counts == counts
    with pytest.raises(ValueError):
        d.evidence(sha256="bad")
    for name in ("trials", "states", "nominations", "edits"):
        backup = counts.pop(name)
        with pytest.raises(ValueError):
            d.evidence(sha256="c" * 64)
        counts[name] = backup
