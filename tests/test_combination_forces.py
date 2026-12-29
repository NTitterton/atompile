"""The new 512-angle tables use their own schedule and independent probe checks."""

import numpy as np
import pytest

from nanollm.workshop import combination_forces as f

q, c = f.q, f.c


@pytest.fixture
def sample():
    rng = np.random.default_rng(66170)
    sites = tuple((i % 16,) for i in range(256))
    return tuple(
        f.Table(sites, rng.integers(-500, 500, (4 * 256, 36), dtype="<i4")) for _ in range(2)
    )


def test_mapping(sample, tmp_path):
    for j, table in enumerate(sample):
        raw = table.pack()
        assert f.Table.unpack(raw).pack() == raw
        f.path(tmp_path, j).write_bytes(raw)
        for bad in (raw[:-8], raw + b"\0" * 144, bytes([0xFF, 0xFF]) + raw[2:]):
            with pytest.raises(ValueError):
                f.Table.unpack(bad)
    word = "1302" * 4
    checked = f.measured(tmp_path, 0)
    y = f.rotation(checked, word)
    assert y.shape == (512, 36)
    assert np.array_equal(y[1::2], sample[1].at(word))
    assert np.array_equal(y[::2], sample[0].at(word))
    windows = f.windows(checked)
    for j in range(15):
        ticks = c.band(y.T, j).T
        expected = c.per_load(ticks, False)["cost"]
        assert expected == q.observed(c.band(windows, j), q.digits(word)[None])[0].tolist()
    for func in (lambda: f.rotation(sample[:1], word), lambda: f.windows(sample[:1])):
        with pytest.raises(ValueError):
            func()


def test_columns(sample, monkeypatch):
    base = "3210" * 4
    bank = f.observations(sample, base)
    assert len(bank) == q.BANDS
    assert all(g.phases == 2 and g.draft == base for g in bank)
    for i in range(q.BANDS):
        assert bank[i].pack() == q.Feedback.measure(base, c.band(f.windows(sample), i), 2).pack()

    def direct(loc, word, loads):
        assert loads == f.b.signed()
        assert loc[:-1] == q.LOCATIONS[0]
        return sample[loc[-1]].at(word)

    monkeypatch.setattr(f.f, "direct", direct)
    rows = f.direct(sample, base)
    assert len(rows) == 4
    assert all(row["total"] == 512 * 36 and row["different"] == 0 for row in rows)
    assert [row["word"][0] for row in rows] == list("0123")


def test_ownership(sample, tmp_path):
    locs = [f.conditions(i) for i in range(f.N)]
    assert len(set(locs)) == 64
    assert len(f.b.signed()) == 36
    assert locs[-1] == (*q.LOCATIONS[-1], 1)
    for i in (False, -1, 64):
        with pytest.raises(ValueError):
            f.path(tmp_path, i)
    target = f.path(tmp_path, 0)
    target.write_bytes(sample[0].pack())
    f.path(tmp_path, 1).symlink_to(target)
    with pytest.raises(ValueError):
        f.read(tmp_path, 1)
    with pytest.raises(ValueError):
        f.models([])
    with pytest.raises(ValueError):
        f.models(["0" * 64])


def test_recorded(monkeypatch):
    if not f.REPORT.exists():
        pytest.skip("Second measurement pending")
    ref = f.sweep.verify_file(f.REPORT, f.digest(f.REPORT))
    assert ref["plan"] == f.digest(f.b.PLAN)
    assert [x["index"] for x in ref["rows"]] == list(range(64))
    assert all(512 < x["size"] <= f.LIMIT for x in ref["rows"])
