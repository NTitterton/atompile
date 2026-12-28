"""The released rows are sufficient to recover individual rotors and start pairs."""

import copy

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.tooth_masks import rebuild
from nanollm.rival import league
from nanollm.workshop import two_archive as data
from nanollm.workshop import two_drives as study


@pytest.fixture(scope="module")
def tables():
    tables = data.drawings()
    return (
        {r["rotor"]: r for r in tables["rotors"].to_pylist()},
        {(r["rotor"], r["mask"]): r for r in tables["masks"].to_pylist()},
    )


def test_rebuild_cuts(tables, tmp_path):
    base, cuts = tables
    assert len(base) == 2 and len(cuts) == 2048
    for side in base:
        distinct = [v for (k, i), v in cuts.items() if k == side and v["canonical"] == i]
        assert len(distinct) == 187
        for row in distinct[::20] + [cuts[side, 963], cuts[side, 975]]:
            z, xyz, bonds = rebuild(base[side], row)
            expected = data.rows.variant(side, row["mask"]).part
            assert np.array_equal(z, expected.atoms.numbers)
            assert np.array_equal(bonds, expected.bonds)
            np.testing.assert_allclose(xyz, expected.atoms.xyz, rtol=0, atol=1e-11)
    for k, records, schema in (("base", base, data.ROTORS), ("cuts", cuts, data.MASKS)):
        target = tmp_path / (k + ".parquet")
        raw = pa.Table.from_pylist(list(records.values()), schema=schema)
        pq.write_table(raw, target)
        assert raw.equals(pq.read_table(target, use_threads=False))


@pytest.mark.parametrize(
    "damage", ["alias", "invalid", "side", "cut", "index", "cap", "degree", "length", "mass", "xyz"]
)
def test_refuse_different_gear_or_invalid_indices(tables, damage):
    base, cuts = tables
    side = "H16"
    rotor = copy.deepcopy(base[side])
    row = copy.deepcopy(cuts[side, 963])
    if damage == "side":
        row["rotor"] = "S8"
    elif damage == "alias":
        row = next(
            v
            for v in cuts.values()
            if v["rotor"] == side and v["rejected"] is None and v["mask"] != v["canonical"]
        )
    elif damage == "invalid":
        row = next(v for v in cuts.values() if v["rotor"] == side and v["rejected"])
    elif damage == "cut":
        row["removed"].append(row["removed"][-1])
    elif damage == "index":
        rotor["bond_index"][1][1] = -1
    elif damage == "cap":
        row["caps"].pop()
    elif damage == "degree":
        row["carbons"] -= 1
    elif damage == "length":
        row["cap_length_angstrom"] = 1.0
    elif damage == "mass":
        row["inertia_amu_a2"] += 1
    elif damage == "xyz":
        rotor["positions_angstrom"][0][0] = float("nan")
    with pytest.raises(ValueError):
        rebuild(rotor, row)


def test_measurement_tables():
    entry = study.entrants("opening")[0]
    t = data.Tables()
    stage = "parents"
    t.schedule(stage, {"a": [entry], "other": [entry]})
    stress = study.installations()[stage][0]
    missing = dict(
        steps=0, status="unseated", admissible=False, reason="Unresolved initial load", credit=0.0
    )
    planned = dict(
        speed=[dict(**missing, failed=["unseated"])] * 4,
        torque=[dict(**missing, requested_steps=16, failures=["unseated"])] * 4,
    )
    t(stage, 0, 0, entry.design, stress, planned)
    m = t.table("measurements", "train")
    assert m.num_rows == 8
    assert len(set(zip(m["case"].to_pylist(), m["drive"].to_pylist(), strict=True))) == 8
    assert m["positive_work_ev"].null_count == 8
    assert t.table("members", "train").num_rows == 2
    [panel] = t.table("panels", "train").to_pylist()
    assert panel["labels"] == ["a", "other"] and panel["passed"] == 0
    assert not panel["score"] and not panel["work_tiebreak"]


def test_restore_only_expected_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "files", lambda split: [("test", "batch-000-0000.json.gz")])
    root = tmp_path / "initial"
    target = tmp_path / "fresh"
    path = "test/batch-000-0000.json.gz"
    league.store(root / path, {"rows": [1.0, 2.0]})
    raw = data.receipts(root, "test")
    data.restore(target, "test", raw)
    assert (root / path).read_bytes() == (target / path).read_bytes()
    with pytest.raises(ValueError):
        data.restore(tmp_path / "lost", "test", raw.slice(0, 0))
    for key, value in (("file", "../escape.gz"), ("study", ".."), ("sha256", "0" * 64)):
        [r] = raw.to_pylist()
        r[key] = value
        with pytest.raises(ValueError):
            data.restore(tmp_path / key, "test", pa.Table.from_pylist([r], schema=raw.schema))
    assert not (tmp_path / "escape.gz").exists()
