"""The first round is shared and copied diagnoses never count as predictions."""

import pyarrow as pa
import pytest

from nanollm.workshop import control_archive as archive
from nanollm.workshop import designer_control as control


def test_receipts_transport_json_only():
    paths = list(archive.inventory())
    assert len(paths) == 294 and len(paths) == len(set(paths))
    assert sum(k == "reference" for k, _, _ in paths) == 4
    assert not any(k == "frozen" and "round-000" in f for k, f, _ in paths)
    assert all(f.endswith((".json", ".json.gz")) and not optional for _, f, optional in paths)
    assert all(not f.startswith("/") and ".." not in f for _, f, _ in paths)


def test_label_excludes_scripted_diagnoses():
    sample = pa.table(dict(id=["league.005.08", "league.005.09"], correct_diagnosis=[True, False]))
    for arm in control.ARMS:
        result = archive.label(sample, arm)
        assert result["id"].to_pylist() == [f"{arm}.005.08", f"{arm}.005.09"]
        assert result["arm"].to_pylist() == [arm] * 2
        assert result["correct_diagnosis"].to_pylist() == (
            [True, False] if arm == "frozen" else [None, None]
        )
    with pytest.raises(ValueError, match="identity"):
        archive.label(archive.label(sample, "local"), "known")


def test_replayed_initial_round_when_available():
    if not (control.REFERENCE / "round-000/commit.json").is_file():
        pytest.skip("Requires the initial 120B league round")
    tester, opt, builds = control.contest.begin()
    _, seal, record = control.shared(control.REFERENCE, builds, tester, opt)
    assert seal == control.settings()["shared"]
    tables = archive.experience.tables(record)
    assert {k: len(v) for k, v in tables.items()} == dict(
        decisions=12, replies=48, offers=384, launches=240
    )
    for tab in tables.values():
        converted = archive.label(tab, "frozen")
        assert converted["id"][0].as_py() == "frozen.000.00"
