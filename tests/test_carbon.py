import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import carbon, index, release, stream
from atompile.fetch import atomic_json, digest
from atompile.records import SCHEMA as FRAME


def frame(z, x=0, *, periodic=False, force=True):
    n = len(z)
    return dict(
        atomic_numbers=z,
        n_atoms=n,
        method="example",
        positions_angstrom=[[float(i), float(x), 0.0] for i in range(n)],
        forces_ev_a=([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]] + [[0.0, 0.0, 0.0]] * (n - 2))
        if force
        else [],
        max_force_ev_a=1.0 if force else None,
        cell_angstrom=(np.eye(3) * 40).tolist(),
        pbc=[periodic, False, False],
        energy_ev=None if periodic else -10.0,
    )


def views(rows, role):
    name = "example-" + role
    token = hashlib.sha256(name.encode()).hexdigest()
    data = pa.RecordBatch.from_pylist(
        [dict(r, source=name, object="data", source_row=i) for i, r in enumerate(rows)],
        schema=FRAME,
    )
    key, base = index.source_batch(data, dict(source=name, object="data", lock_id=token), 0)
    loc = pa.record_batch(
        [
            *base.columns,
            index.hex_column(key),
            *(
                pa.array([1] * len(rows), type=pa.from_numpy_dtype(index.COUNTS[k]))
                for k in ("copies", "sources")
            ),
            pa.repeat(True, len(rows)),
            pa.repeat(True, len(rows)),
            pa.repeat(role == "audit", len(rows)),
        ],
        schema=index.SCHEMA,
    )
    return data, loc, token


def test_membership_and_residuals():
    data, loc, _ = views(
        [frame([6, 1]), frame([6, 6], periodic=True), frame([1, 1]), frame([6, 8]), frame([17, 6])],
        "pool",
    )
    assert carbon.mask(data).tolist() == [True, True, False, False, False]
    combined = stream.join(data, loc, None)
    for i in range(2):
        sample = combined.slice(i, 1)
        out = carbon.annotate(sample, loc["composition_split"][i].as_py()).to_pylist()[0]
        assert out["n_carbon"] == i + 1
        assert out["net_force_ev_a"] == 0 and out["force_norm_ev_a"] == pytest.approx(np.sqrt(2))
        if i:
            assert out["large_residual"] is None and out["torque_ev"] is None
            assert out["energy_ev"] is None
        else:
            assert out["torque_ev"] == 1 and out["large_residual"]
            assert out["relative_torque_a"] == pytest.approx(1 / np.sqrt(2))
    with pytest.raises(ValueError, match="hydrocarbon"):
        carbon.annotate(combined, "train")
    with pytest.raises(ValueError, match="split"):
        carbon.annotate(combined.slice(0, 1), "audit")


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("max_force_ev_a", 0.0, "maximum"),
        ("force_origin", "frame", "assigned"),
        ("force_discrepancy", None, "assigned"),
        ("geometry_sha256", "0" * 64, "coordinates"),
        ("forces_ev_a", [[0.0, 0.0, 0.0]], "assigned"),
    ],
)
def test_preserve_ani_reference(column, value, reason):
    data, loc, _ = views([frame([6, 1])], "pool")
    row = dict(
        stream.join(data, loc, None).to_pylist()[0],
        source="ani2x",
        force_origin="ani_reference",
        force_discrepancy=True,
    )
    b = pa.RecordBatch.from_pylist([row], schema=stream.SCHEMA)
    numbers = carbon.totals(carbon.annotate(b, row["composition_split"]))
    assert numbers["changed"] == numbers["reference"] == 1
    row[column] = value
    with pytest.raises(ValueError, match=reason):
        carbon.annotate(
            pa.RecordBatch.from_pylist([row], schema=stream.SCHEMA), row["composition_split"]
        )


def parent(tmp_path):
    src = tmp_path / "parent"
    pkg = release.Package(src)
    unique = {}
    for i in range(1, 400):
        z = [6] + [1] * i
        unique.setdefault(index.identity(bytes(z))[1], frame(z))
        if len(unique) == 3:
            break
    assert set(unique) == {"train", "validation", "test"}
    rows = [*unique.values(), frame([6, 8]), frame([1, 1]), frame([6, 6], force=False)]
    for role, items in [("pool", rows), ("audit", [frame([6, 1], x=1)])]:
        values, loc, token = views(items, role)
        for name, b, key in [
            ("frames", values, f"example-{role}-{token[:16]}.parquet"),
            ("geometry_index", loc, f"{role}-0000.parquet"),
        ]:
            path = tmp_path / key
            pq.write_table(pa.Table.from_batches([b]), path)
            pkg.table(name, role, path)
    for name in carbon.NOTICES:
        path = tmp_path / name
        path.write_text("{}")
        pkg.add(path, "provenance/" + name)
    atomic_json(src / "manifest.json", dict(files=pkg.files, counts=dict(pkg.totals)))
    return src


def test_end_to_end_conversion_and_rejection(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    audit = importlib.import_module("check_carbon")
    src = parent(tmp_path)
    out = tmp_path / "carbon"
    with pytest.raises(ValueError, match="manifest"):
        carbon.build(src, out, sha256="wrong")
    with pytest.raises(ValueError, match="outside"):
        carbon.build(src, src / "carbon")
    with pytest.raises(ValueError, match="space"):
        carbon.build(src, out, reserve=10**24)
    assert not out.exists()
    info = carbon.build(src, out, sha256=digest(src / "manifest.json"), reserve=0)
    assert info["rows"] == 4 and info["counts"][carbon.NAME] == dict.fromkeys(carbon.SPLITS, 1)
    with pytest.raises(FileExistsError):
        carbon.build(src, out)
    checked = audit.verify(out, src, info["sha256"], info["parent"])
    assert checked["checked"] == 6 and checked["retained"] == 4
    with pytest.raises(ValueError, match="parent"):
        audit.verify(out, src, parent_signature="wrong")
    key = f"data/{carbon.NAME}/train/part-00000.parquet"
    row = pq.ParquetFile(out / key).read().to_pylist()[0]
    row["forces_ev_a"][0][1] = -1
    pq.write_table(pa.Table.from_pylist([row], schema=carbon.SCHEMA), out / key)
    with pytest.raises(ValueError, match="Changed"):
        audit.verify(out, src)
    receipt = json.loads((out / "manifest.json").read_bytes())
    receipt["files"][key].update(sha256=digest(out / key), bytes=(out / key).stat().st_size)
    atomic_json(out / "manifest.json", receipt)
    with pytest.raises(ValueError, match="observations"):
        audit.verify(out, src)
