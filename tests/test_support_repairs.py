"""A small support menu, including its linkage to the common rotor."""

from types import SimpleNamespace

import numpy as np
import pytest

from atompile import support_repairs as m


def test_counts():
    count = m.sizes(512, 192, 4200, 1030, 7)
    assert count["readouts"] == {"test": 19 * 4 * 192}
    assert count["programs"]["geometry"] == 34319
    assert count["questions"] == {"repair": 768, "challenge": 768}
    assert count["targets"] == count["inputs"]
    assert count["loads"] == {"search": 56, "repair": 128}
    for bad in [
        (2, 192, 4000, 1500, 3),
        (4, 512, 5000, 2000, 4),
        (512, 192, 4000, 199, 7),
        (4, 8, 31000, 10000, 2),
    ]:
        with pytest.raises(ValueError):
            m.sizes(*bad)
    with pytest.raises(ValueError):
        m.evidence("unused", sha256="unknown")


def test_rejections():
    rejected = dict(paths=[0, 3, 4, 5, 15, 27], status="imbalance")
    other = dict(
        paths=[0, 2, 3, 4, 6, 32],
        status="eligible",
        caps=999,
        drift_A=0.02,
        carbon_sha256="c" * 64,
        margin=None,
        k_A2=None,
    )
    rows = [rejected, other]
    invalid, ok = m.programs(rows)
    assert invalid["carbon_sha256"] is None and invalid["partition"] == "test"
    assert ok["partition"] == "train" and ok["gear"] == "restore-00-02-03-04-06-32"
    assert not list(m.springs(rows, "test"))
    (r,) = m.springs(rows, "train")
    assert r["id"] == 1 and r["margin"] is None
    with pytest.raises(ValueError):
        list(m.springs(rows, "typo"))


def test_prompt_splits():
    values = dict(
        cuts=[[i, 45, 22, -3, 41] for i in (3, 5, 8, 8, 8)],
        fills=[[8, i, 35, 0, 13] for i in (85, 110, 130, 17)],
        twists_udeg=[31001] * 8,
    )
    cases = [
        dict(
            inputs=values,
            id=f"test-000-{i}",
            removed=[0, 1, 2, i + 4, 15],
            menu=[40, 69, 21, 19],
            margins=[-191919],
        )
        for i in (0, 1)
    ]
    for track in m.TRACKS:
        out = list(m.questions(track, cases))
        assert len({row["id"] for row in out}) == 8
        assert all(set(x) == {"id", "prompt"} and "191919" not in x["prompt"] for x in out)
        assert out[0]["prompt"] != out[2]["prompt"]
    assert "margins" not in next(m.menus(cases))
    with pytest.raises(ValueError):
        list(m.questions("key", cases))


def test_geometry_only():
    kinds = [-1] * 20 + [1] * 77
    f = {
        "chains": [[v, [n, n + 1], 45, 120, -10, n] for n, v in enumerate(kinds)],
        "ppm": list(range(97)),
    }
    rows = list(m.paths(f))
    assert rows[-1]["path"] == 76 and rows[-1]["energy_ppm"] == 96
    assert rows[1]["energy_ppm"] == -1
    stock = SimpleNamespace(chains=tuple(tuple(x[1]) for x in f["chains"][:20]))
    parts = m.factory(stock, rows)
    assert parts["chains"][-1] == [1, [96, 97]]
    with pytest.raises(ValueError):
        m.factory(stock, rows[::-1])
    with pytest.raises(ValueError):
        m.Workshop(stock, parts, {}).build("unseen")


def test_missing_score(monkeypatch):
    n = 4
    q = {"player": "base", "id": 0, "shift": 0, "logits": [1.0] * 20}
    monkeypatch.setattr(m.joined, "rows", lambda *args: iter([q]))
    with pytest.raises(ValueError):
        m.recover(None, n)
    raw = {"0": m.g.pack({k: np.zeros((16, 20), np.float32) for k in m.g.order(False)}, 16)}
    read = list(m.readouts(raw, n))
    assert len(read) == 19 * 16
    monkeypatch.setattr(m.joined, "rows", lambda *args: iter(read))
    assert m.recover(None, n) == raw
    read.append(q)
    with pytest.raises(ValueError):
        m.recover(None, n)
