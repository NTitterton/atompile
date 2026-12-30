"""Rebuild every published prompt without access to any answer key or submission."""

import json

from atombench import edits, files, practice
from nanollm.workshop import benchmark_archive as a


def test_portable_packets_only(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Prompt builder tried to read grades")

    files.report.cache_clear()
    edits.track.cache_clear()
    allowed = set(a.INPUTS)
    seen = set()
    original = files._get

    def guarded(name):
        assert name in allowed
        seen.add(name)
        return original(name)

    monkeypatch.setattr(files, "_get", guarded)
    monkeypatch.setattr(practice, "key", forbidden)
    monkeypatch.setattr(practice, "predictions", forbidden)
    for name in a.api.NEW:
        monkeypatch.setattr(type(edits.track(name)), "_answers", property(forbidden))
    folder = tmp_path / "prompts"
    try:
        doc = a.prepare(folder)
        proof = a.check(folder, doc["sha256"])
        assert seen == allowed
        assert proof["cases"] == 608 and proof["prompts"] == 896
        assert proof["packets"] == doc["packets"]
        db = a.api.evidence(folder, sha256=doc["sha256"])
        assert set(db.files) == {"provenance/" + k for k in a.sources()} | {
            f"data/questions/{k}/{k}.parquet" for k in a.api.COUNTS["questions"]
        }
        assert tuple(a.SCHEMA.names) == a.api.COLUMNS
        assert set(a.api.COLUMNS) == {
            "id",
            "prompt",
            "track",
            "event",
            "view",
            "position",
            "response",
            "choices",
            "prompt_sha256",
        }
        assert all(len(a.api.packet(db, k)) == v for k, v in proof["bytes_by_split"].items())
        assert a.check(folder, doc["sha256"], public=True) == proof
        if a.RECEIPT.is_file():
            ref = json.loads(a.RECEIPT.read_bytes())
            for k in ("counts", "packets", "sources", "scripts", "inputs", "package", "card"):
                assert ref[k] == doc[k]
        if a.PROOF.is_file():
            original_doc = json.loads(a.PROOF.read_bytes())
            for k in proof.keys() - {"dataset"}:
                assert proof[k] == original_doc[k]
    finally:
        files.report.cache_clear()
        edits.track.cache_clear()
