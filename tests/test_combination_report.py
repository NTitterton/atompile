"""Check two orders, stored grades, report reconstruction and corrupted data."""

import gzip
import json

import numpy as np
import pytest

from nanollm.workshop import combination_report as s


def test_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "TABLE", tmp_path / "scores.gz")
    rows = [dict(id=i) for i in range(s.g.act.N)]
    sha = s.store(rows, False)
    assert s.load_rows(s.TABLE) == rows
    assert s.store(rows, True) == sha
    with pytest.raises(ValueError):
        s.store(rows, False)
    with pytest.raises(ValueError):
        s.store(rows[::-1], True)
    for bad in [s.a.WRITE(rows[:-1]), s.a.WRITE(rows) + b" "]:
        s.TABLE.write_bytes(gzip.compress(bad))
        with pytest.raises(ValueError):
            s.load_rows(s.TABLE)
    monkeypatch.setattr(s, "LIMIT", 1024)
    with pytest.raises(ValueError):
        s.load_rows(s.TABLE)


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "TABLE", tmp_path / "scores.gz")
    monkeypatch.setattr(s, "REPORT", tmp_path / "record.json")
    monkeypatch.setattr(s.b.t, "excluded", lambda: set())
    tables = s.tables
    sites = ((4,),) + ((),) * 255
    x = np.zeros((259, 36), dtype="<i4")
    x[:4] = np.array([[4000], [2000], [3000], [5000]])
    ma, mb = tables.Table(sites, x), tables.Table(sites, x // 2)
    for i, t in enumerate((ma, mb)):
        tables.path(tmp_path, i).write_bytes(t.pack())
    word = "0" * 16
    probes = tables.observations((ma, mb), word)
    choices = {k: [word] * 15 for k in s.g.act.ENTRIES}
    rows = s.task((tmp_path, 0, choices, probes, False))
    assert rows == s.task((tmp_path, 0, choices, probes, True))
    assert all(r["hindsight"]["word"] == "00001" + "0" * 11 for r in rows)
    n = s.g.act.N
    rows = [dict(rows[i % 15], id=i) for i in range(n)]
    full = {k: v * 32 for k, v in choices.items()}
    indices = {k: [4] * n for k in s.g.act.TESTERS}
    probs = {k: np.broadcast_to(np.eye(8)[4], (n, 8)) for k in indices}
    ctx = dict(submitted={"physical": "a", "ranked": "b"}, observations="seal")
    monkeypatch.setattr(s, "decisions", lambda *args: (ctx, probes * 32, full, indices, probs))
    monkeypatch.setattr(s, "run", lambda *args: rows)
    result = s.grade(tmp_path, ["a", "b"], "seal", workers=1, reserve=1, verify=False)
    assert s.check(s.digest(s.REPORT)) == result
    assert result["metrics"]["policies"]["independent"]["mean"] == (16 + 4) / 512
    assert result["metrics"]["primary"]["worst_ticks"] == 0
    assert result["metrics"]["policies"]["hindsight"]["mean"] == (4 + 1) / 512
    report = json.loads(s.REPORT.read_bytes())
    report["metrics"]["policies"]["independent"]["mean"] = 0
    s.REPORT.write_bytes(s.a.WRITE(report))
    with pytest.raises(ValueError, match="aggregate"):
        s.check(s.digest(s.REPORT))


def test_published():
    if not s.REPORT.exists():
        pytest.skip("Waiting for final grades")
    report = s.check(s.digest(s.REPORT))
    assert report["rows"] == 480
    scores = report["metrics"]
    assert len(scores["offsets"]) == 4
    assert len(scores["policies"]) == 34
    assert scores["primary"]["pairs"] == 1440
    assert scores["policies"]["hindsight"]["exact"] == 480
    assert scores["policies"]["separate"]["nonadditive"] == 0
    for t in scores["testers"].values():
        assert 0 <= t["regret"] <= t["worst"] and t["plays"] == 480
