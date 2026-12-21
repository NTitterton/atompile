"""Check provenance across CPU builds independently of any future grades."""

import gzip
import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def handoff(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("drive_handoff")


@pytest.mark.parametrize("name", ["tooth-index", "bidirectional"])
def test_freeze_only_the_original_four_stages(handoff, name, monkeypatch, tmp_path):
    h = handoff
    batch = dict(
        development={},
        shortlist={"choices": [2, 3, 4], "weights": [0.2, 0.3, 0.5]},
        validation={},
        selection={"choices": [4]},
    )
    for k, v in batch.items():
        (tmp_path / (k + ".json")).write_text(json.dumps(v))
    archive = tmp_path / "runs.json.gz"
    archive.write_bytes(gzip.compress(json.dumps(dict(**batch, test={}, duration={})).encode()))
    lock = tmp_path / "choice.json"
    report = h.STUDIES[name]
    calls = []

    def summary(cfg, rows, path):
        assert tuple(rows) == h.PHASES
        return dict(
            protocol=cfg["version"], stages={}, roles={"overall": [4]}, reference={}
        ), b"data"

    monkeypatch.setattr(report, "summarize", summary)
    monkeypatch.setattr(report.study, "measured", lambda *args: calls.append(args))

    def run(verb, file=None):
        return h.process(name, tmp_path, file, lock, verb, 2, Path("inputs"), False)

    expected = run("freeze")
    assert run("check", archive) == expected
    assert not calls
    assert run("test", archive) == expected
    assert run("duration") == expected
    assert [c[1] for c in calls] == ["test", "duration"]
    assert all(c[3] == batch["selection"] for c in calls)
    # Keep the same selection but perturb a recorded probability at roundoff scale.
    changed = dict(batch["shortlist"], weights=[0.2 + 1.0e-14, 0.3, 0.5])
    (tmp_path / "shortlist.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Changed choice"):
        run("test")
    assert len(calls) == 2


def test_fail_on_missing_data(handoff, tmp_path):
    path = tmp_path / "archive.gz"
    path.write_bytes(gzip.compress(b'{"selection":{}}'))
    with pytest.raises(ValueError, match="order"):
        handoff.read_batch(tmp_path, path)
    with pytest.raises(ValueError, match="Incomplete"):
        handoff.identity(handoff.indexing, dict(roles={}), {}, b"")
