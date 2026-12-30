"""Run the same solver on a range without making a new measurement report."""

from pathlib import Path

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import repeat_exchanges

    return repeat_exchanges


def test_guard(api, tmp_path):
    with pytest.raises(ValueError):
        api.repeat("test", tmp_path, "abc", None, 0, 3, 1, 1)
    with pytest.raises(ValueError):
        api.repeat("train", tmp_path, "abc", "abc", 0, 3, 1, 1)
    for bounds in [(-1, 4, 3), (0, False, 1), (1, 1, 1), (0, 3, 0), (0, 3, 17)]:
        with pytest.raises(ValueError, match="range"):
            api.repeat("train", tmp_path, "x", None, *bounds, 1)


def test_range(api, tmp_path, monkeypatch):
    j = api.j
    tasks = [
        (None, dict(parent=str(i) * 64, id=i, pairs=list(range(n))), {})
        for i, n in enumerate((2, 4, 4, 1))
    ]

    def call(start=1, end=3):
        return api.repeat("train", tmp_path, "abc", None, start, end, 2, 1)

    def name(i, mode="record"):
        return j.filename(tmp_path, "train", mode, tasks[i][1])

    order = []

    def generate(selected, label, root, stage, mode, reserve, workers):
        assert mode == "repeat" and stage == "train" and workers == 2
        ids = [job[1]["id"] for job in selected]
        order.extend(ids)
        for i in ids:
            p = name(i, mode)
            p.parent.mkdir(exist_ok=True)
            if not p.exists():
                p.write_bytes(name(i).read_bytes())

    monkeypatch.setattr(j, "requests", lambda *args: ({}, tasks.copy()))
    monkeypatch.setattr(j, "decode", lambda *args: None)
    monkeypatch.setattr(j, "generate", generate)
    name(0).parent.mkdir(parents=True)
    name(2).write_bytes(b"two")
    with pytest.raises(ValueError, match="incomplete"):
        call()
    assert not order
    with pytest.raises(ValueError, match="parents"):
        call(end=5)
    name(0).write_bytes(b"zero")
    assert call() == 2 and order == [2, 0]
    assert not name(1, "repeat").exists()
    name(2, "repeat").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Different repeat"):
        call()
    name(2, "repeat").unlink()
    name(2, "repeat").symlink_to(name(2))
    with pytest.raises(ValueError):
        call()
