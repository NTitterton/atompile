from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import warm_rim as m
from nanollm.workshop import warm_starts as p
from nanollm.workshop import warm_steps as s


def setup(seed):
    cfg = p.settings()
    cfg.update(hold_fs=5, heating_fs=5, sample_fs=1, read_after_fs=3)
    a = np.array([[1.0, 1, 0], [21.0, 0, 0], [40.0, 0, 2], [0, 45.0, 1]])
    b = m.Fixture(np.array([6, 6, 1, 6]), a, a)
    ref = dict(potential_eV=0.0)
    gear = SimpleNamespace(fixture=b, zero=np.column_stack((a, np.zeros_like(a))), meta=ref)

    def energy(x):
        r = x - a
        return float(np.sum(r**2)), -2 * r

    engine = SimpleNamespace(compute=energy, version=p.VERSION)
    job = next(j for j in p.jobs(cfg) if j["seed"] == seed)
    return cfg, gear, engine, job


def test_heating_then_restart(tmp_path):
    cfg, g, e, j = setup(62101)
    b = g.fixture
    q, v, bath = s.startup(cfg, j, b)
    assert np.any(v)
    first = s.phase(g, e, j, cfg, q, v, "heat", 0, bath)
    row, raw = first
    assert len(row["samples"]) == 6 and row["samples"][0][5] == 0
    assert row["samples"][-1][5] != 0
    x, y = tmp_path / "measure.txt", tmp_path / "measure.bin"
    s.write_point(x, y, row, raw)
    assert s.reread(x, y) == first
    q, v, _ = s.endpoint(row, b, raw)
    for label, load in list(s.phases(cfg, j).items())[1:]:
        later, items = s.phase(g, e, j, cfg, q, v, label, load, None)
        assert later["start"] == row["end"]
        assert later["initial_state"] == row["endpoint"]
        assert later["samples"][0][:5] == row["samples"][-1][:5]
        assert later["samples"][-1][5] == 0
        assert (later["samples"][-1][6] == 0) == (load == 0)
        assert len(items) == len(raw)
        s.endpoint(later, b, items)
    y.write_bytes(raw[:75] + b"A" + raw[76:])
    with pytest.raises(ValueError, match="Different state"):
        s.reread(x, y)
    y.write_bytes(raw)
    x.write_bytes(x.read_bytes().replace(b"heat", b"cool"))
    with pytest.raises(ValueError, match="Changed integration"):
        s.reread(x, y)


def test_reject_changed_coordinates_and_rate():
    cfg, g, e, j = setup(0)
    b = g.fixture
    q, v, bath = s.startup(cfg, j, b)
    row, packed = s.phase(g, e, j, cfg, q, v, "positive", 1000, bath)
    assert row["samples"][-1][0] > 0
    row["samples"][-1][1] += 0.01
    with pytest.raises(ValueError):
        s.endpoint(row, b, packed)


def test_unstable_trial(tmp_path):
    cfg, g, e, j = setup(0)
    b = g.fixture
    q, v, bath = s.startup(cfg, j, b)
    v[0] = 10000.0
    info, raw = s.phase(g, e, j, cfg, q, v, "negative", -1000, bath)
    assert info["stop"] == dict(step=3, reason="displacement")
    assert info["end"] is None and not raw
    files = tmp_path / "result", tmp_path / "state"
    s.write_point(*files, info, raw)
    assert s.reread(*files) == (info, raw)
    files[1].write_bytes(b"123")
    with pytest.raises(ValueError, match="failure"):
        s.reread(*files)


@pytest.mark.parametrize("seed", [0, 62101])
def test_resume_and_reverse(tmp_path, monkeypatch, seed):
    cfg, g, e, j = setup(seed)
    calls = []

    @contextmanager
    def engine(*args):
        calls.append(1)
        yield e

    g.engine = engine
    monkeypatch.setattr(s, "validated", lambda *a: (cfg, dict(cases=[j], fixtures=[g.meta])))
    monkeypatch.setattr(s.p, "recover", lambda *a: g)
    monkeypatch.setattr(s.Simulator, "local", lambda: None)
    monkeypatch.setattr(s, "require_space", lambda *a: None)
    args = (tmp_path.resolve(), None, None, None, None, 0)
    n = 4 if seed else 3
    for step, expected in [("measure", n), ("measure", n), ("repeat", 2 * n)]:
        assert s.worker((*args, step, 1)) == (j["id"], j["steps"])
        assert len(calls) == expected
    path, _ = s.locations(tmp_path, "measure", j, "negative")
    path.unlink()
    assert s.worker((*args, "measure", 1)) == (j["id"], j["steps"])
    assert len(calls) == 2 * n + 1


def test_budget_and_safe_write(tmp_path):
    with pytest.raises(ValueError):
        s.require_space(tmp_path, 1e22, 2)
    x = tmp_path / "file"
    s.exact(x, b"abc")
    with pytest.raises(ValueError):
        s.exact(x, b"cde")
    other = tmp_path / "link"
    other.symlink_to(x)
    with pytest.raises(ValueError):
        s.exact(other, b"abc")
