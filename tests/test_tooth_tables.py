import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from atompile import tooth
from nanollm.gears import league, tournament
from nanollm.gears.parts import REFERENCE


def test_complete_challenge_records_include_failed_engagements(tmp_path):
    cfg = json.loads(Path("configs/tooth.json").read_bytes())
    case = league.challenges(cfg, "training", seed=913, epoch=0)[0]
    move = [0, 2, 80.0, -1, 3]
    failure = dict(
        status="unseated",
        reason="No initial collision-free mesh",
        admissible=False,
        accurate=False,
        steps=0,
        utility=-1.0,
    )
    work = [(move, c, "training", False) for c in case]
    rows = tooth.episode(
        cfg,
        "origin",
        "trim_league",
        "training",
        move,
        case,
        [failure] * 3,
        2,
        seed=913,
        epoch=1,
        reward=0.0,
    )
    proof = tooth.write(tmp_path / "case.parquet", rows, tooth.CASES)
    assert proof["rows"] == 3
    table = pq.read_table(tmp_path / "case.parquet")
    assert table["delivery_fraction"].null_count == 3
    assert table["opponent"].to_pylist() == [3, 3, 3]
    assert table["episode_utility"].to_pylist() == [-1, -1, -1]
    assert table["driver_edit"].to_pylist() == [0, 0, 0]
    receipt = tmp_path / "measurements.json"
    receipt.write_text(json.dumps(dict(arguments="bad", metrics=[failure] * 3)))
    with pytest.raises(ValueError, match="changed"):
        tooth.metrics(receipt, "origin", work)


@pytest.mark.skipif(not REFERENCE.exists(), reason="Requires reference table")
def test_public_variants_preserve_original_assembly_site_identity(tmp_path):
    cfg = json.loads(Path("configs/tooth.json").read_bytes())
    arena = tournament.Arena(cfg)
    path = tmp_path / "rotors.parquet"
    info = tooth.write(path, tooth.rotor_rows(arena), tooth.EDIT)
    assert info["rows"] == 88
    table = pq.ParquetFile(path)
    assert table.schema_arrow == tooth.EDIT
    for group in [0, len(arena.a) // 4, table.num_row_groups - 1]:
        for sample in table.read_row_group(group).to_pylist():
            mapping = np.array(sample["assembly_index"])
            labels = np.array(sample["bushing"])
            new = mapping == -1
            assert not np.any(labels & new)
            assert new.sum() == len(sample["cap_bond_source"])
            assert len(mapping) == len(sample["positions_angstrom"])
            assert len(set(mapping[~new])) == sum(~new)
            parent = set(sample["deleted_assembly_indices"]) | set(mapping[~new])
            expected = (
                arena.source.driver_ids
                if sample["rotor"] == "driver"
                else arena.source.follower_ids
            )
            assert parent == set(expected)


def test_intervention_and_step_sensitivity():
    from types import SimpleNamespace

    from nanollm.gears import tooth_report

    spec = [13, 24, 79.75, 2, 6]
    lock = {"selected": {"trim_random": {"program": spec}}}
    original = SimpleNamespace(span=78.0, axial=2.0, clock=2)
    controls = tooth_report.controls(original, lock)
    assert controls["trim_random_uncut"] == [0, 0, 79.75, 2, 6]
    assert controls["trim_random"] == spec
    a = dict(
        accurate=True, status="completed", utility=0.25, admissible=True, delivery_fraction=0.6
    )
    b = dict(
        accurate=False, status="collision", utility=-0.8, admissible=False, delivery_fraction=None
    )
    changes = tooth_report.sensitivity([a, b, b], [b, b])
    assert changes["changed_pass"] == 1 and changes["changed_outcome"] == 1
    assert changes["max_delivery_change"] is None
    stats = tooth_report.values([a, b, b])
    assert stats["delivered"] == [0.6, 0, 0] and sum(stats["pass_fraction"]) == 1
    with pytest.raises(ValueError, match="catalog changed"):
        tooth_report.check_catalog({"3": {"atoms": 10}}, {"3": {"count": 10}})
