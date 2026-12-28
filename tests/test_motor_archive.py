"""Lossless motor rows and an allowlist of replay paths independent of Hub content."""

import gzip
import json

import pyarrow as pa
import pytest

from nanollm.rival import league
from nanollm.workshop import motor_archive as data


def test_paths_are_disjoint_and_respect_shared_batch():
    inventory = {k: set(data.files(k)) for k in data.SPLITS}
    assert {k: len(v) for k, v in inventory.items()} == dict(
        train=290, validation=24, test=248, editor=204, assignment=82
    )
    assert sum(map(len, inventory.values())) == len(set().union(*inventory.values()))
    assert all(not p.endswith(".safetensors") for _, p in inventory["train"])
    assert ("frozen", "round-000/proposal.json.gz") not in inventory["train"]
    assert ("motor", "round-000/proposal.json.gz") in inventory["train"]
    with pytest.raises(ValueError):
        list(data.files("train/../editor"))


def test_restore_does_not_trust_filenames_or_receipts(tmp_path):
    src = tmp_path / "input"
    for unit, key in data.files("validation"):
        league.store(src / unit / key, dict(installation=key))
    table = data.receipts(src, "validation")
    dest = tmp_path / "restored"
    data.restore(dest, "validation", table)
    assert data.receipts(dest, "validation").equals(table)
    rows = table.to_pylist()
    for i, value in enumerate(
        ({"study": "../../unknown"}, {"file": "../escape.json"}, {"sha256": "0" * 64})
    ):
        changed = [dict(rows[0], **value), *rows[1:]]
        with pytest.raises(ValueError, match="Unexpected"):
            data.restore(
                tmp_path / f"bad-{i}",
                "validation",
                pa.Table.from_pylist(changed, schema=table.schema),
            )
    with pytest.raises(ValueError, match="Incomplete"):
        data.restore(tmp_path / "partial", "validation", table.slice(0, 1))
    broken = gzip.compress(json.dumps(dict(sha256="0" * 64, data={"x": 1})).encode())
    with pytest.raises(ValueError, match="signature"):
        data.check_bytes("a.json.gz", broken)


def test_editor_panel_keeps_empty_starts():
    folder = data.live.ROOT
    if not data.ev.record_path(folder / "readings", 95).is_file():
        pytest.skip("Optional 96 steady torque inputs")
    plan = data.live.readings()
    stamp, records = data.panels.collect(folder, plan)
    tables = data.panel_tables(plan, records)
    assert len(tables["members"]) == 96
    assert len(tables["measurements"]) == stamp["launches"] == 384
    assert sum(tables["measurements"]["admissible"].to_pylist()) == sum(
        tables["panels"]["passed"].to_pylist()
    )


def test_known_search_has_no_learned_fault_predictions():
    root = data.g.ROOT
    if not (root / "known/round-000/commit.json").exists():
        pytest.skip("Optional torque control records")
    output = []
    data.play.run(
        "known",
        root,
        limit=1,
        portable=True,
        emit=lambda i, c: output.append(data.decisions("known", c)),
    )
    rows = output[0]
    assert [len(rows[k]) for k in ("decisions", "replies", "offers", "measurements")] == [
        12,
        48,
        384,
        240,
    ]
    assert rows["replies"]["correct_diagnosis"].null_count == 48
    assert all(code[3:9] == "000059" for code in rows["replies"]["code"].to_pylist())
