from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from atompile.fetch import BLOCK, Budget, fetch, multipart_tag
from atompile.field_probes import convert, image_pairs, interpolate, probe, read
from atompile.paired import HOST, FieldFile, pairs


def box(grid, second=None, *, task="mp-7", side=2.0):
    structure = {
        "lattice": {"matrix": (np.eye(3) * side).tolist()},
        "sites": [{"species": [{"element": "C", "occu": 1}], "abc": [0] * 3, "xyz": [0] * 3}],
    }
    fields = {"total": {"data": grid.tolist()}}
    if second is not None:
        fields["diff"] = {"data": second.tolist()}
    return gzip.compress(
        json.dumps(
            {"task_id": task, "data": {"poscar": {"structure": structure}, "data": fields}}
        ).encode()
    )


def test_trilinear_periodicity_and_images():
    grid = np.arange(8).reshape(2, 2, 2)
    coords = np.array([[0, 0, 0], [0, 0, 0.5], [0.25, -0.75, 0.25], [0.25, 0.25, 0.25]])
    assert interpolate(grid, coords) == pytest.approx([0, 1, 3.5, 3.5])
    cell = np.eye(3) * 2
    p, im, r, mid = image_pairs(cell, np.zeros((1, 3)), cutoff=2.1)
    assert p.tolist() == [[0, 0]] * 3
    np.testing.assert_allclose(im, -np.eye(3))
    np.testing.assert_allclose(mid, im / 2)
    np.testing.assert_allclose(r, 2.0)
    skew = np.array([[4.0, 0, 0], [3.6, 1.1, 0], [0, 0, 7.0]])
    p, im, r, mid = image_pairs(skew, np.array([[0.01, 0.2, 0.1], [0.92, 0.2, 0.1]]))
    assert p[0].tolist() == [0, 1]
    assert im[0].tolist() == [-1, 0, 0]
    assert r[0] == pytest.approx(0.36)


def test_spin_components_and_identity(tmp_path):
    ones = np.ones((2, 2, 2))
    elf = tmp_path / "elf.gz"
    chg = tmp_path / "chg.gz"
    elf.write_bytes(box(ones * 0.3, ones * 0.7))
    chg.write_bytes(box(np.full((5, 6, 7), 4.0)))
    row = probe(elf, chg, "mp-7")
    assert row["moment"] is None
    np.testing.assert_allclose(row["elf_mid_first"], 0.3)
    np.testing.assert_allclose(row["elf_mid_second"], 0.7)
    np.testing.assert_allclose(row["rho_mid_e_a3"], 0.5)
    with pytest.raises(ValueError, match="limit"):
        read(elf, "mp-7", limit=20)
    with pytest.raises(ValueError, match="task ID"):
        probe(elf, chg, "mp-10")
    chg.write_bytes(box(ones * 4, side=1.9))
    with pytest.raises(ValueError, match="Different"):
        probe(elf, chg, "mp-7")
    chg.write_bytes(box(ones * 4.2))
    with pytest.raises(ValueError, match="charge"):
        probe(elf, chg, "mp-7")


def test_paired_export(tmp_path: Path):
    files = [box(np.full((2, 2, 2), 0.5)), box(np.full((4, 4, 4), 4.0))]
    row = ["mp-7"]
    for content in files:
        row.extend((len(content), hashlib.md5(content, usedforsecurity=False).hexdigest()))
    lock = tmp_path / "lock.gz"
    lock.write_bytes(
        gzip.compress(
            json.dumps({"origin": HOST, "use": "local research only", "pairs": [row]}).encode()
        )
    )
    root = tmp_path / "raw"
    for f, content in zip(next(pairs(lock)), files, strict=True):
        path = f.local(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        assert fetch(None, f, root, Budget(10000, 1)).complete
    info = convert(lock, 0, 1, 1)
    assert info["records"] == 1
    assert info["pairs"] > 3
    assert convert(lock, 0, 1, 1) == info
    exported = pq.read_table(next((tmp_path / "views").glob("*.parquet")))
    assert exported["task_id"][0].as_py() == "mp-7"


def test_field_multipart_configuration(tmp_path):
    data = b"xy" * (5 * BLOCK)
    p = tmp_path / "example"
    p.write_bytes(data)
    tag = multipart_tag(p, 8 * BLOCK)
    assert tag != multipart_tag(p)
    f = FieldFile("chgcars/mp-1.json.gz", len(data), tag)
    dest = f.local(tmp_path)
    dest.parent.mkdir(parents=True)
    p.replace(dest)
    assert fetch(None, f, tmp_path, Budget(100, 1)).upstream == "etag8:" + tag
    with pytest.raises(ValueError, match="key"):
        FieldFile("chgcars/../secret", len(data), tag)
    with pytest.raises(ValueError, match="part size"):
        FieldFile(f.key, 2, tag)
