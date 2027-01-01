"""Resume launch blocks safely. Test reverse matching before accessing blind panels."""

import gzip
from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import brake_trials as t

d, score = t.d, t.score


def fixture(keys):
    zero = score.receiver(np.zeros((5, 128, 16), np.float64)).pack()
    return [[w, zero] for w in keys]


def test_blocks_partial_final():
    assert len(t.batches([d.s.name(i) for i in range(30720)])) == 240
    assert list(map(len, t.batches([d.s.name(i) for i in range(1129)]))) == [128] * 8 + [105]
    for bad in ([], [d.REFERENCE, d.REFERENCE]):
        with pytest.raises(ValueError):
            t.batches(bad)


def test_both_orders_and_restart(tmp_path):
    keys = [d.REFERENCE, "3" * 16]
    header = dict(split="train", protocol=d.PIN)

    def dont_run(words):
        raise AssertionError("Should have read the checkpoint")

    with pytest.raises(ValueError, match="Missing"):
        t.block(tmp_path, header, "repeat", 0, keys, dont_run)
    saved = t.block(tmp_path, header, "measure", 0, keys, fixture)
    assert t.block(tmp_path, header, "measure", 0, keys, dont_run) == saved
    for wrong in (dict(header, protocol="a" * 64), dict(header, code="b" * 64)):
        with pytest.raises(ValueError, match="Changed"):
            t.block(tmp_path, wrong, "measure", 0, keys, dont_run)
    with pytest.raises(ValueError, match="Changed"):
        t.block(tmp_path, header, "measure", 0, keys[::-1])

    def mismatch(w):
        rows = fixture(w)
        rows[0][1][2] = "e" * 64
        return rows

    with pytest.raises(ValueError, match="Changed launch series"):
        t.block(tmp_path, header, "repeat", 0, keys, mismatch)
    assert not (tmp_path / "train/repeat" / t.filename(0)).exists()
    assert t.block(tmp_path, header, "repeat", 0, keys, fixture) == saved
    assert t.collect(tmp_path, header, keys) == saved
    (tmp_path / "train/repeat" / t.filename(1)).write_bytes(b"")
    with pytest.raises(ValueError, match="inventory"):
        t.collect(tmp_path, header, keys)


def test_bad_signature(tmp_path):
    head = dict(split="test")
    keys = [d.REFERENCE]
    t.block(tmp_path, head, "measure", 0, keys, fixture)
    path = tmp_path / "test/measure" / t.filename(0)
    data = d.read(path, t.digest(path), t.ONE, packed=True)
    data["rows"][0][1][2] = "1" * 64
    path.write_bytes(gzip.compress(d.encode(data), mtime=0))
    with pytest.raises(ValueError, match="Changed"):
        t.block(tmp_path, head, "measure", 0, keys)
    with pytest.raises(ValueError, match="directory"):
        t.folder(path, "train", "measure", True)


def test_reject_symlinks(tmp_path):
    root = tmp_path / "run"
    root.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Redirected"):
        t.folder(root, "train", "measure", True)
    folder = t.folder(tmp_path, "train", "measure", True)
    (folder / t.filename(0)).symlink_to(tmp_path / "unused")
    with pytest.raises(ValueError, match="Redirected"):
        t.block(tmp_path, dict(split="train"), "measure", 0, [d.REFERENCE], fixture)


def test_labels_are_locked_first(monkeypatch, tmp_path):
    pin = "a" * 64
    monkeypatch.setattr(t, "VOTE", tmp_path / "vote.json")
    monkeypatch.setattr(d, "FIT", tmp_path / "fit.json")
    t.ballot("train", pin, None)
    with pytest.raises(ValueError, match="precede"):
        t.ballot("train", pin, "b" * 64)
    for part in ("test", "repeat"):
        with pytest.raises(ValueError, match="Need"):
            t.ballot(part, pin, None)
    d.FIT.write_bytes(b"{}")
    votes = {
        p: {
            n: ["00"] * d.SIZES[p]
            for n in ("league", "supervised", "fixed", "base", "position", "local")
        }
        for p in ("test", "repeat")
    }
    record = dict(version="brake-players-1", design=pin, training=t.digest(d.FIT), votes=votes)
    t.VOTE.write_bytes(d.encode(record))
    signed = t.digest(t.VOTE)
    for panel in ("test", "repeat"):
        t.ballot(panel, pin, signed)
        with pytest.raises(ValueError, match="another"):
            t.ballot(panel, "1" * 64, signed)
    votes["test"]["base"][24] = "44"
    t.VOTE.write_bytes(d.encode(record))
    with pytest.raises(ValueError, match="Missing choices"):
        t.ballot("repeat", pin, t.digest(t.VOTE))
    with pytest.raises(ValueError, match="Missing or changed"):
        t.ballot("test", pin, signed)


def test_canonical_archive_roundtrip(tmp_path, monkeypatch):
    words = ["3" * 16, "1" * 16, "2" * 16]
    root = tmp_path / "run"
    root.mkdir()
    meta = dict(split="train", protocol=d.PIN)
    monkeypatch.setattr(t, "roster", lambda *args: (meta, words))
    monkeypatch.setitem(d.REPORTS, "train", tmp_path / "out.json")
    monkeypatch.setattr(t.search.m.f, "budget", lambda *args: None)
    for stage in t.PHASES:
        t.block(root, meta, stage, 0, words, fixture)
    target = d.REPORTS["train"]
    assert not target.exists()
    report = t.archive("train", "record", d.PIN, None, root, 1)
    assert report["totals"]["drawings"] == 3
    assert report["repeats"] == 1920
    assert t.archive("train", "verify", d.PIN, None, root, 1) == report
    assert t.archive("train", "check", d.PIN, None, Path("unused"), 1) == report
    with pytest.raises(ValueError, match="original files"):
        t.archive("train", "record", d.PIN, None, root, 1)
    target.write_bytes(d.encode(dict(report, repeats=1921)))
    with pytest.raises(ValueError):
        t.archive("train", "check", d.PIN, None, root, 1)


def test_public_drawings():
    if not d.PLAN.exists():
        pytest.skip("Pending public questions")
    plan = d.read(d.PLAN, t.digest(d.PLAN))
    assert plan["eligibility"] == t.digest(Path(d.__file__))
    for split in d.PANELS:
        names = d.names(plan["drafts"][split], split)
        assert d.stamp(names) == plan["inventory"][split]["sha256"]
    for split in d.PANELS:
        report = d.REPORTS[split]
        if report.exists():
            doc = d.read(report, t.digest(report))
            assert doc["design"] == t.digest(d.PLAN)
            assert doc["words"] == plan["inventory"][split]["sha256"]
            assert doc["totals"]["launches"] == doc["repeats"] == 640 * d.DRAWINGS[split]
            if split != "train":
                t.ballot(split, t.digest(d.PLAN), doc["ballot"])
