"""Complete exchange measurements, control actions, failures and resumability."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import exchange_jobs as j

g, q, f, t = j.g, j.q, j.f, j.table


@pytest.fixture(scope="module")
def example():
    i = 664
    parent = g.originals()["train"][i]
    prior = q.read(f.earlier.measurements("train"))[i]
    row = g.screen(parent, g.Screen(set(), set(), set()))
    assert len(row["pairs"]) == 134 and row["id"] == prior["id"] == parent["id"]
    return parent, row, prior


@pytest.fixture(scope="module")
def responses(example):
    parent, row, previous = example
    return f.observe(parent, row, previous=previous)


def test_six_old_and_one_more(example, responses):
    parent, row, previous = example
    meta, gains = responses
    assert len(meta["rebuilt"]) >= 7
    assert meta["max_relative_error"] < 2e-8 and not meta["failed"]
    assert "rebuild" not in meta["transfer"]
    assert len(meta["repeated_controls"]) == 6 and meta["moves"] == 134
    old = f.earlier.validate(parent, previous)
    expected = np.rint((old[1:] / old[0] - 1) * 1e6).astype(np.int64)
    moves = g.moves(row)
    for o, y in zip(parent["options"], expected, strict=True):
        np.testing.assert_array_equal(gains[moves.index(q.edit(o))], y)


def test_rounding_guards():
    x = np.array([0.500099, -0.499901, 2.500101, -0.50011, 2.0, -5.5])[:, None]
    assert f.borderline(x) == [0, 1, 5]
    with pytest.raises(ValueError):
        f.change(np.asarray([np.nan]), 1.0)
    for bad in (np.zeros(16), np.full(16, 1.00000003), np.ones((1, 16))):
        with pytest.raises(ValueError):
            f.relative(np.ones(16), bad)


def test_all_required_and_both_hindsight(monkeypatch, example):
    parent, row, _ = example
    moves = g.moves(row)
    start = np.asarray(parent["body_carbons"])
    order = {g.c.stamp(m.indices(start)): i for i, m in enumerate(moves)}
    y = np.ones((len(moves), 16))
    y[5, :8] = 2
    y[7, 8:] = 2
    y[9, 8:] = 3
    y[11, :] = 1 + 2000.5 / 1e6
    visits = []

    def direct(p, ids):
        assert p == parent
        i = order.get(g.c.stamp(ids))
        visits.append(i)
        if i == 9:
            raise ValueError("Unrestrained mode")
        return dict(
            stiffness_A2=(y[i] if i is not None else np.ones(16)).tolist(),
            checks=dict(initial_work=1e-15),
            hub=1,
            rim=[10] * 16,
        )

    monkeypatch.setattr(f, "solve", direct)
    monkeypatch.setattr(f, "reduced", lambda *a: (y, dict()))
    meta, gains = f.observe(parent, row, required=[0, 1, 2])
    assert sorted(visits[1:]) == [0, 1, 2, 5, 7, 9, 11] and visits[0] is None
    assert meta["near_rounding"] == [11] and meta["failed"] == [[9, "Unrestrained mode"]]
    assert t.best(gains) == [5, 7] and np.all(gains[9] == t.FAILED)
    assert np.all(t.game(gains)[9] == -1)
    raw = j.encode("tag", meta, gains)
    assert j.decode(raw, "tag", row, dict(required=[0, 1, 2]))[0] == meta
    incomplete = dict(required=[0, 1, 2, 4])
    with pytest.raises(ValueError, match="checks"):
        j.decode(raw, "tag", row, incomplete)


def test_fallback_and_fail_closed(monkeypatch, example):
    parent, row, previous = example

    def fake(p, ids):
        return dict(stiffness_A2=[1.0] * 16, checks=dict(initial_work=0), hub=1, rim=[1] * 16)

    def unstable(ids):
        raise ValueError("Unstable parent")

    monkeypatch.setattr(f, "solve", fake)
    monkeypatch.setattr(f.cr, "Transfer", unstable)
    meta, gains = f.observe(parent, row, required=[1])
    assert len(meta["rebuilt"]) == 134
    assert meta["transfer"]["rebuild"] == "ValueError" and (gains == 0).all()

    def broken(p, ids):
        if g.c.stamp(ids) != row["parent"]:
            raise ValueError("Carbon identifiers changed")
        return fake(p, ids)

    monkeypatch.setattr(f, "solve", broken)
    with pytest.raises(ValueError, match="identifiers"):
        f.observe(parent, row, required=[1])
    with pytest.raises(ValueError):
        f.observe(parent, row, previous=previous, required=[1])


def test_resume_and_repeat(example, responses, monkeypatch, tmp_path):
    parent, row, previous = example
    meta, x = responses
    settings = dict(previous=previous)
    job = (parent, row, settings)
    calls = []

    def measure(*args, **kw):
        calls.append(args)
        return responses

    monkeypatch.setattr(f, "observe", measure)
    monkeypatch.setattr(g, "BUDGET", lambda *a: None)
    for mode in ["record", "repeat"]:
        path = j.filename(tmp_path, "train", mode, row)
        path.parent.mkdir(parents=True)
        assert j.worker(job, tmp_path, "train", mode, "abc", 1) == row["id"]
        j.worker(job, tmp_path, "train", mode, "abc", 1)
    assert len(calls) == 2
    out, tables = j.collect([job], "abc", tmp_path, "train", True)
    assert out["summary"]["response_entries"] == 2144
    np.testing.assert_array_equal(x, tables[0])
    raw = path.read_bytes()
    for corrupt in (raw[:-1], raw + b" ", raw[:-1] + bytes([raw[-1] ^ 2])):
        with pytest.raises(ValueError):
            j.decode(corrupt, "abc", row, settings)
    with pytest.raises(ValueError):
        j.decode(raw, "different", row, settings)
    bad = deepcopy(meta)
    bad["rebuilt"] = []
    with pytest.raises(ValueError):
        j.decode(j.encode("abc", bad, x), "abc", row, settings)
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="changed"):
        j.collect([job], "abc", tmp_path, "train", True)


def test_unsealed_requests():
    with pytest.raises(ValueError):
        j.requests("train", "abc", "def")
    with pytest.raises(ValueError):
        j.requests("test", "abc", None)
    with pytest.raises(ValueError, match="digest"):
        j.deployment(None, "abc", [])
    with pytest.raises(ValueError):
        j.filename(Path("scratch"), "train", "record", {"parent": "../a"})


def test_receipts():
    if not all(p.is_file() for p in j.REPORTS.values()):
        pytest.skip("Complete responses pending")
    for name, path in j.REPORTS.items():
        data = j.json.loads(path.read_bytes())
        assert data["source"] == j.sources() and data["stage"] == name
        assert data["protocol"] == j.api.SPEC
        assert data["inventory"] == j.digest(g.PLAN)
        assert data["max_relative_error"] <= f.TOLERANCE
        assert data["summary"]["moves"] == sum(row["moves"] for row in data["rows"])
        assert data["summary"]["unresolved"] == sum(data["stops"].values())
        assert data["choices"] == (j.digest(j.DECISIONS) if name == "test" else None)
