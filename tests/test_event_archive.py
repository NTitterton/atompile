"""Rebuild a separated question edition with access to an input-only list."""

import json
from pathlib import Path

from nanollm.workshop import event_archive as a


def test_nine_packets(tmp_path, monkeypatch):
    allowed = {
        "extension-questions.json",
        "protected-drawings.json",
        "protected-initial.json",
        "protected-initial.json.gz",
        "inspection-drawings.json",
        "inspection-initial.json",
        "inspection-initial.json.gz",
        "sign-examples.json",
        "torque-bids-questions.json",
        "support-questions.json",
    }
    seen = set()
    original = Path.open

    def guard(self, *args, **kwargs):
        if self.parent.resolve() == Path("reports").resolve():
            assert self.name in allowed, self
            seen.add(self.name)
        return original(self, *args, **kwargs)

    root = tmp_path / "packets"
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", guard)
        doc = a.prepare(root)
        proof = a.check(root, doc["sha256"])
        assert proof == a.check(root, doc["sha256"], public=True)
    assert seen == allowed
    assert doc["sources"]["extension-questions.json"] == a.api.PIN
    db = a.api.evidence(root, sha256=doc["sha256"])
    assert a.api.replay(db) == dict(
        prompts=9024, packets=9, bytes_by_split={k: v.size for k, v in a.api.EVENTS.items()}
    )
    assert sum(proof["bytes_by_split"].values()) == 8810988
    assert set(db.files) == {"provenance/" + k for k in a.sources()} | {
        f"data/questions/{k}/{k}.parquet" for k in a.api.EVENTS
    }
    assert set(a.SCHEMA.names) == {
        "id",
        "prompt",
        "event",
        "role",
        "position",
        "unit",
        "case_index",
        "view",
        "response",
        "description",
        "prompt_sha256",
    }
    for path, tested in [(a.RECEIPT, doc), (a.PROOF, proof)]:
        if path.is_file():
            published = json.loads(path.read_bytes())
            for k in ("scripts", "counts", "package", "sources", "raw"):
                assert tested[k] == published[k]
