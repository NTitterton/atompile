import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import quality, records


def test_cluster_result_rotates_and_translates_and_does_not_mix_structures():
    x = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [2, 0, 1], [3, 0, 1], [7, 5, 4]])
    f = np.array([[1.0, 0.0, 0.0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 0]])
    sizes = [2, 2, 1]
    ref = quality.residuals(sizes, x, f)
    np.testing.assert_allclose(ref["net_force_ev_a"], [0, 0, 0])
    np.testing.assert_allclose(ref["relative_torque_a"], [0, 1 / np.sqrt(2), 0])
    assert ref["large_residual"].tolist() == [False, True, False]
    rot = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    moved = quality.residuals(sizes, x @ rot + 13, f @ rot)
    for name in ref:
        np.testing.assert_allclose(moved[name], ref[name], atol=1e-13)
    with pytest.raises(ValueError):
        quality.residuals(sizes, x[:-1], f)


def test_assignment_ignores_identity_but_reports_cross_element_moves():
    z = [1, 1, 6]
    forces = np.eye(3)
    exact = quality.compare(z, forces, forces + 1e-7)
    assert exact["matches_within_tolerance"] and not exact["requires_permutation"]
    assert exact["moved"] == 0
    result = quality.compare(z, forces, forces[[1, 2, 0]])
    assert result["requires_permutation"]
    assert result["moved"] == 3 and result["between_elements"] == 2
    assert result["assigned_max_ev_a"] == 0
    assert not quality.compare(z, forces, 2 * forces)["matches_within_tolerance"]
    with pytest.raises(ValueError):
        quality.compare(z, forces, forces[:1])


def test_direct_comparison_catches_wrong_sources_and_atom_order(tmp_path):
    examples = [
        dict(
            atomic_numbers=[1, 6],
            positions_angstrom=[[0, 0, 0], [i + 0.2, 0, 0]],
            n_atoms=2,
            configuration=str(i),
            energy_ev=-float(i),
            source_row=i,
            forces_ev_a=[[0.1, 1, 0], [-0.1, -1, 0]],
            source="fixture",
            pbc=[i == 0, False, False],
        )
        for i in range(3)
    ]
    raw = [{k: r[v] for k, v in quality.RAW.items()} for r in examples]
    src = tmp_path / "independent.parquet"
    pq.write_table(pa.Table.from_pylist(raw), src, row_group_size=1)
    table = pa.Table.from_pylist(examples, schema=records.SCHEMA)
    selected = table.take(pa.array([0, 2]))
    quality.source_check(src, selected)
    with pytest.raises(ValueError, match="order"):
        quality.source_check(src, table.take(pa.array([1, 0])))
    raw[2]["atomic_forces"].reverse()
    pq.write_table(pa.Table.from_pylist(raw), src)
    with pytest.raises(ValueError, match="atomic_forces"):
        quality.source_check(src, selected)
    diagnostic = quality.audit_block(table.to_batches()[0], "token", 13, None, {})
    assert diagnostic["frame_row"].to_pylist() == [14, 15]
    assert diagnostic["source_row"].to_pylist() == [1, 2]
    assert diagnostic["large_residual"].to_pylist() == [True, True]


def test_suspect_force_exclusion_precedes_deduplication(tmp_path):
    from atompile import index, lookup
    from atompile.fetch import digest

    name = "data/geometry_index/pool/pool-0000.parquet"
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    rows = [
        dict(
            source=k,
            geometry_sha256="a" * 64,
            has_forces=True,
            in_audit=False,
            composition_split="train",
        )
        for k in ["ani2x", "ani1x"]
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=index.SCHEMA), path)
    manifest = {
        name: dict(
            config="geometry_index",
            split="pool",
            bytes=path.stat().st_size,
            sha256=digest(path),
            rows=2,
        )
    }

    def run(labels, allow=False):
        stream = lookup.matches(tmp_path, manifest, "train", None, None, None, labels, allow)
        return lookup.choose(stream, 1, False, None)[0]["source"]

    assert run(["forces"]) == "ani1x"
    assert run(["forces"], True) == run([]) == "ani2x"


def test_frozen_direction_config_must_exclude_suspect_source(tmp_path):
    from atompile import direction
    from atompile.fetch import atomic_json

    path = tmp_path / "rules.json"
    config = dict(version="local-force-v1", sizes={k: 1 for k in direction.NAMES})
    atomic_json(path, config)
    with pytest.raises(ValueError):
        direction.setting(path)
    atomic_json(path, dict(config, excluded_force_sources=["ani2x"]))
    assert direction.setting(path)["sizes"] == config["sizes"]
