"""Question identity and exact repeated measurement are independent gates."""

import copy

import pytest

from nanollm.workshop import site_preference as d


def test_synthetic():
    head = [0] * 127
    tails = [[1, i, 0, 0, j, 55, 2, 3, 5] for i in range(d.s.SITES) for j in range(8)]
    z = dict(header=head, tails=tails, inputs=d.fp([head + r for r in tails]))
    d.check_ids(z)
    for index in (0, 4, 6):
        bad = copy.deepcopy(z)
        bad["tails"][0][index] = 24
        bad["inputs"] = d.fp([head + r for r in bad["tails"]])
        with pytest.raises(ValueError, match="gain bin"):
            d.check_ids(bad)


def test_pair(tmp_path):
    def phase(k, v):
        folder = tmp_path / k
        folder.mkdir(exist_ok=True)
        (folder / "run.json").write_bytes(d.encode(dict(phase=k, values=v)))

    phase("first", dict(raw=0))
    phase("repeat", dict(raw=0))
    assert d.compare(tmp_path) == d.encode(dict(raw=0))
    phase("repeat", dict(raw=1))
    with pytest.raises(ValueError, match="repeated"):
        d.compare(tmp_path)


def test_coverage():
    panel, _, stamp = d.context()
    assert len(panel.labels) == 1256 and stamp["tokens"] == 170816
    assert 0 < stamp["observed"] < 1176
    if d.PLAN.is_file():
        _, info = d.frozen(d.digest(d.PLAN))
        assert len(info["tails"]) == 1256


def test_published():
    if not d.OUTPUT.is_file():
        pytest.skip("Need the actual two GPU passes")
    result = d.record(d.digest(d.PLAN), None, "check", None)
    assert -1 <= result["primary"] <= 1
    assert len(result["archive"]) == 64


def test_synthetic_archive(tmp_path, monkeypatch):
    panel, _, _ = d.context()
    count = len(panel.labels)
    info = dict(inputs="d" * 64)
    pin = "e" * 64
    raw = {k: [[0.0] * size for _ in range(count)] for k, size in d.s.q.READS.items()}
    vals = dict(plan=pin, native_sha256="7" * 64, torch="test", cuda="test", raw=raw, **info)
    for k in d.p.STAGES:
        path = tmp_path / k
        path.mkdir()
        (path / "run.json").write_bytes(d.encode(dict(phase=k, values=vals)))
    monkeypatch.setattr(d, "frozen", lambda token: ((panel, None, None), info))
    monkeypatch.setattr(d, "SCORES", tmp_path / "data.json.gz")
    monkeypatch.setattr(d, "OUTPUT", tmp_path / "grade.json")
    out = d.record(pin, tmp_path, "record", 1)
    assert out["primary"] == pytest.approx(-1)
    assert out == d.record(pin, tmp_path, "verify", None)
    assert out == d.record(pin, None, "check", None)
    d.OUTPUT.write_bytes(b"{}")
    with pytest.raises((ValueError, RuntimeError)):
        d.record(pin, None, "check", None)
