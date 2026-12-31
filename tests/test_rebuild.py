"""Tests for two-stage screening and a separate deployment score."""

import json
from copy import deepcopy

import pytest

from atompile.fetch import digest
from nanollm.rival import game, league
from nanollm.workshop import rebuild as r


def test_splits():
    sites = r.sites()
    assert len(sites["train"]) == 1408
    assert sites["train"] == tuple(r.shims.sites()["train"][i] for i in r.SOURCE_IDS)
    assert set(range(4, 132)).isdisjoint(r.SOURCE_IDS)
    assert len(set(sites["train"] + sites["test"] + r.shims.sites()["test"])) == 1408 + 384 + 256
    for k in r.PANELS[1:]:
        assert sites[k] == sites["test"][: len(sites[k])]
        assert r.schedule(k)["count"] == r.settings()["panels"][k]["count"]
        assert r.schedule(k)["launches"] == sum(8 * len(set(r.assigned(k, x))) for x in sites[k])
    assert r.schedule("train")["launches"] == 45056
    assert r.schedule("opening")["launches"] == 3072
    assert r.schedule("screen")["launches"] + 3072 == r.schedule("test")["launches"]
    assert r.mode("refine") == {"pitches": 16, "dt": 0.00125}
    with pytest.raises(ValueError):
        r.mode("private")


def test_moves():
    for s in r.sites()["train"] + r.sites()["test"]:
        base = r.menu(s)
        assert [b.s8 for b in base] == [0, 0, 0, 0, 128, 0, 832]
        assert all(b.h16 == 963 for b in base)
        assert base[:3] == tuple(r.shims.choices(s)[i] for i in (4, 0, 3))
        for i in (3, 5):
            assert base[i].with_mount(base[i + 1]) == base[i]
            assert base[i + 1].with_mount(base[i]) == base[i + 1]
            assert base[i].masks != base[i + 1].masks
        assert r.assigned("opening", s) + r.assigned("screen", s) == r.assigned("test", s)
        assert r.assigned("train", s) == base[3:]
        for i, x in enumerate(base):
            if i == 1:
                continue
            b = r.designs()[i]
            assert abs(b.span - x.span - s.span * 0.23) <= 0.025001
            assert abs(b.axial - x.axial - s.axial * 0.92) <= 0.100001


def pair(k):
    starts = [dict(steps=4, admissible=k == i, credit=0.0) for i in range(8)]
    return dict(speed=starts[:4], torque=starts[4:])


def test_physical_matches(monkeypatch):
    site = game.Installation(0, 0, 0, 0, 0, 0)
    monkeypatch.setattr(r.rows, "verify", lambda b, site, spec, p: r.rows.score(p))
    records = [pair(i) for i in range(6)]
    label = r.inspect("test", site, records)
    assert len(label) == 7
    assert label[1] == label[2]
    assert label[3]["passed"] == [0, 0, 1, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        r.inspect("test", site, records[1:])


@pytest.mark.parametrize("panel", r.PANELS)
def test_bound_before_measuring(panel, tmp_path):
    with pytest.raises(ValueError):
        r.run(tmp_path, panel, seal="bad")


@pytest.mark.parametrize("panel", r.PANELS[1:])
def test_check_predecessor(tmp_path, monkeypatch, panel):
    note = dict(protocol=r.PIN, schedule=r.schedule("test"))
    for k, title in zip(
        ("training", "fit", "opening", "choices", "screen"),
        ("TRAIN", "FIT", "OPENING", "CHOICES", "SCREEN"),
        strict=True,
    ):
        path = tmp_path / k
        path.write_text(k)
        note[k] = digest(path)
        monkeypatch.setattr(r, title, path)
    before = tmp_path / "published.json"
    before.write_text(json.dumps(note))
    monkeypatch.setitem(r.PREREQUISITES, panel, before)
    assert r.authorize(panel, digest(before)) == digest(before)
    r.TRAIN.write_text("changed")
    with pytest.raises(ValueError):
        r.authorize(panel, digest(before))


def test_train_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(
        r.study, "measure", lambda pool, builds, site, spec: [pair(i) for i in range(len(builds))]
    )
    monkeypatch.setattr(r.rows, "verify", lambda b, site, spec, p: r.rows.score(p))
    monkeypatch.setattr(r.study, "identity", lambda: {"version": 1})
    monkeypatch.setattr(r.study, "compatible", lambda host: None)
    # These two synthetic entries fit in a small temporary filesystem.
    first = r.run(tmp_path, "train", pool=True, stop=2, reserve=1)
    assert first[0]["launches"] == 64
    assert first[0]["steps"] == 256
    assert first == r.run(tmp_path, "train", stop=2)
    assert first == r.run(tmp_path, "train", pool=True, stop=2, reserve=1)
    with pytest.raises(ValueError, match="Missing"):
        r.run(tmp_path, "train", stop=3)
    original = league.restore(tmp_path / r.directory("train", 0))
    for key in ("site", "seal", "plan"):
        d = deepcopy(original)
        d["request"][key] = 33
        monkeypatch.setattr(league, "restore", lambda p, item=d: item)
        with pytest.raises(ValueError, match="commitment"):
            r.run(tmp_path, "train", stop=2)
