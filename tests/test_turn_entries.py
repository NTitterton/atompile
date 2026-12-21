"""Reconstruct committed decisions using prompts and policy records only."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import turn_entries

    return turn_entries


def test_short_decisions_and_roundtrip(reader, tmp_path):
    index = reader.Entries()
    preview = index.collect(preview=True)
    assert preview["selected"] is None
    assert preview["panels"]["all"]["entries"] == 210
    assert preview["panels"]["all"]["distinct"] == 173
    assert preview["panels"]["seven"]["entries"] == 60
    assert not any("full-test" in f or "grade" in f for f in preview["files"])
    for label, role in [
        ("all/coordinates-short/geometry.league", "all"),
        ("seven/field-short/contact.league", "seven"),
    ]:
        path = tmp_path / (role + ".json")
        index.export(label, path)
        values = json.loads(path.read_bytes())
        assert list(values) == index.ids[role]
        assert reader.fingerprint(list(values.values())) == preview["entries"][label]
        with pytest.raises(FileExistsError):
            index.export(label, path)
    with pytest.raises(ValueError):
        index.export("unknown", tmp_path / "out.json")
    with pytest.raises(ValueError):
        index.add("all", "new", index.ids["all"][::-1], ["220"] * 960)
    row = index.rows["seven"][0]
    banned = next(k for k in reader.moves.CODES if k not in row["codes"])
    with pytest.raises(ValueError):
        index.add("seven", "new", index.ids["seven"], [banned] * 336)
    with pytest.raises(ValueError):
        index.table("scan", "0" * 64)


def test_paths_and_duplicates(reader):
    words = list(reader.moves.CODES)
    reader.check_history(words[:5] + words[2:5], words)
    for history in (
        words[:4],
        words[:5] + words[4:6],
        [words[0]] * 6,
        words[:4] + ["999", words[0]],
    ):
        with pytest.raises(ValueError):
            reader.check_history(history, words)
    with pytest.raises(ValueError):
        reader.unique([("x", 1), ("x", 0)])


def test_search_predictions(reader, monkeypatch):
    obj = reader.Entries()
    cfg = json.loads(Path("configs/disjoint-turns.json").read_bytes())
    panel = obj.rows["seven"]
    keywords = cfg["single"]["primary"] + cfg["single"]["controls"]
    names = [
        f"{a}.{b}.{c}"
        for a in cfg["search"]["inputs"]
        for b in cfg["search"]["stages"]
        for c in reader.STYLES
    ]
    submission = dict(
        ids=obj.ids["seven"],
        menu=reader.dj.PIN,
        plan=reader.digest(Path("configs/disjoint-turns.json")),
        short_only=False,
        single={k: [r["codes"][1] for r in panel] for k in keywords},
        search={name: [r["codes"][:5] + [r["codes"][4]] for r in panel] for name in names},
    )
    monkeypatch.setattr(obj, "read", lambda *_: submission)
    obj.disjoint()
    assert len(obj.hashes) == 25 and len(set(obj.hashes.values())) == 2
    obj.hashes.clear()
    obj.answers.clear()
    submission["search"][names[0]][0][-1] = panel[0]["codes"][5]
    with pytest.raises(ValueError):
        obj.disjoint()


def test_complete_archive_when_available(reader, tmp_path):
    if not reader.REPORT.exists():
        pytest.skip("Requires all committed policies")
    entries = reader.Entries()
    ref = json.loads(reader.REPORT.read_bytes())
    assert entries.collect() == ref
    assert ref["panels"]["all"]["entries"] == 599
    assert ref["panels"]["seven"]["entries"] == 145
    assert (
        entries.hashes["all/main/short.sft"]
        == entries.hashes["all/variation-short/raw.delivery.sft"]
    )
    for panel, f in (("all", reader.test.parse), ("seven", reader.dj.parse)):
        name = panel + "/main/full.league"
        path = tmp_path / panel
        entries.export(name, path)
        pos = f(path.read_bytes(), entries.rows[panel])
        assert list(np.asarray(reader.moves.CODES)[pos]) == entries.answers[name]
