"""Exercise the portable chemical lookup using only files in the checkout."""

import base64
import gzip
import hashlib
import importlib
import json
import re
from pathlib import Path

import pytest


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("formula_view")


def test_portable_includes_all_carbon_rows(view):
    folder = Path("examples/data")
    raw = (folder / "formulas.html").read_text()
    assert "formulas.html" in (folder / "breakdown.html").read_text()
    assert "fetch(" not in raw and "script src=" not in raw and len(raw.encode()) < 1_000_000
    before, after = view.TEMPLATE.read_text().split(view.PROGRAM)
    assert raw.startswith(before) and raw.endswith(after)
    data = json.loads(re.search(r'id="metadata">([^<]+)</script>', raw)[1])
    assert data["sha256"] == json.loads(Path("reports/formulas.json").read_text())["csv_sha256"]
    sets = set()
    entries = carbon = 0
    parts = re.findall(r'id="shard-(\d+)">([^<]+)</script>', raw)
    assert len(parts) == view.SHARDS
    for i, (index, block) in enumerate(parts):
        assert int(index) == i
        payload = gzip.decompress(base64.b64decode(block, validate=True))
        assert len(payload) == data["lengths"][i]
        for record in payload.split(b"\n#")[1:]:
            key, *values = record.splitlines()
            assert view.shard(key) == i and key not in sets and values
            sets.add(key)
            elements = key.split(b".")
            assert len(elements) <= 2 or view.CORE.issuperset(elements)
            for line in values:
                role, ratio, *counts = line.split(b",")
                assert len(ratio.split(b".")) == len(elements) and role in [b"0", b"1", b"2", b"3"]
                assert len(counts) == 7 and int(counts[0]) >= int(counts[1]) > 0
                if key in (b"C", b"H.C"):
                    carbon += int(counts[3])
                entries += 1
    assert len(sets) == data["systems"] == 5286
    assert entries == data["entries"] == 75326
    assert carbon == 2073047


def test_full_view_filter_and_pin(view, tmp_path):
    header = "split,formula," + ",".join(view.formulas.FIELDS) + "\n"
    data = (header + "train,H2C1,4,3,9,2,1,0,0\ntrain,H2C1O1,8,8,88,4,3,0,0\n").encode()
    path = tmp_path / "counts.csv.gz"
    path.write_bytes(gzip.compress(data))
    pin = {
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "splits": {
            k: {"formulas": {"frames": {"groups": 2 if k == "train" else 0}}}
            for k in view.formulas.PARTS
        },
    }
    assert set(view.groups(path, pin, False)) == {b"H.C"}
    assert set(view.groups(path, pin, True)) == {b"H.C", b"H.C.O"}
    with pytest.raises(ValueError, match="pinned"):
        view.groups(path, dict(pin, csv_sha256="0" * 64), False)
