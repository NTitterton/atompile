"""Recover the earlier dashboard and every finer start from the shipped data."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from scripts.workshop import gallery_shaft_map as ui


def test_samples_reject_missing_and_altered_labels():
    raw = ui.source.io.store.read(ui.RULES.RAW, 25_000_000)
    z = raw[0]["rows"]["cold_forward"]
    blocks = [b["result"] for b in [z["startup"], *z["later"]]]
    ok = all(not ui.finer.limits(b) for b in blocks)
    score = math.fsum(b["load_work_ev"] for b in blocks) / 3 if ok else 0.0
    sample = ui.sample(z, ok, score)
    assert sample[:2] == [ok, score]
    assert len(sample[2]) == 3
    for field, credit in ((not ok, score), (ok, score + 1)):
        with pytest.raises(ValueError):
            ui.sample(z, field, credit)
    with pytest.raises(ValueError):
        ui.sample(None, ok, score)


def test_signed_fine_scope():
    if not ui.finer.OUT.exists():
        pytest.skip("No signed finer grid yet")
    raw = ui.OUT.read_bytes()
    report = json.loads(ui.REPORT.read_bytes())
    assert (
        hashlib.sha256(raw).hexdigest() == report["sha256"]
        and len(raw) == report["bytes"] <= ui.LIMIT
    )
    assert report["program"] == ui.digest(Path(ui.__file__))
    assert raw.startswith(ui.PREFIX) and raw.endswith(b";\n")
    data = json.loads(raw[len(ui.PREFIX) : -2])
    assert (
        data["pins"]
        == report["sources"]
        == dict(
            tolerance=ui.finer.MANIFEST,
            nominal=ui.digest(ui.BEFORE),
            mount=ui.digest(ui.RULES.OUT),
            finer=ui.digest(ui.finer.OUT),
            raw=ui.digest(ui.finer.RAW),
        )
    )
    assert data["wheels"] == list(ui.GEARS)
    assert data["earlier"] == [28, 30] and data["steps"] == list(ui.finer.STEPS)
    assert len(data["cases"]) == 32
    result = json.loads(ui.finer.OUT.read_bytes())
    counts = windows = 0
    for w, name in enumerate(data["wheels"]):
        retained = []
        for j, item in enumerate(data["cases"]):
            assert item["opening"] == j % 16 and item["sign"] == ui.finer.DIRECTIONS[j // 16]
            assert [len(arm[w]) for arm in item["conditions"]] == [3, 3, 3, 2]
            if all(r[0] for cond in item["conditions"][:3] for r in cond[w]):
                retained.append([item["opening"], item["sign"]])
            for cond in item["conditions"]:
                for flag, credit, values in cond[w]:
                    assert flag == (len(values) == 3 and not any(v[4] for v in values))
                    assert credit == (math.fsum(v[3] for v in values) / 3 if flag else 0.0)
                    counts += 1
                    windows += len(values)
        assert sorted(retained) == sorted(result["all_three"]["scores"][name]["complete"])
        assert len(retained) == data["combined"][w]
    assert counts == report["launches"] == 704
    assert windows == report["intervals"] == data["intervals"]
