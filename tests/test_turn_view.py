"""Validate the self-contained comparison, without requiring any model runtime."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import turn_arrays as moves


@pytest.fixture
def viewer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import turn_view

    return turn_view


@pytest.mark.parametrize("split", ["validation", "test"])
def test_view(viewer, split):
    own = split == "validation"
    path = viewer.DEFAULT.with_name("turns-validation.html") if own else viewer.DEFAULT
    if not own and not path.exists():
        pytest.skip("Requires the final Full Turns view")
    a, b = viewer.TEMPLATE.read_text().split(viewer.DATA)
    source = path.read_text()
    assert source.startswith(a) and source.endswith(b)
    data = json.loads(source[len(a) : -len(b)])
    assert data["split"] == split
    grades = Path(f"reports/full-{split}.json")
    assert data["grade"] == digest(grades)
    ref = json.loads(grades.read_bytes())
    ids = [r["id"] for r in data["questions"]]
    assert len(ids) == len(set(ids)) == moves.SIZES[split]
    assert viewer.results.fingerprint(ids) == ref["roles"][split]["cycles"]["order"]
    receipt, policies = viewer.policies(own, ids)
    assert receipt == data["entries"]

    def decode(raw, dtype):
        return np.frombuffer(base64.b64decode(raw, validate=True), dtype)

    for method, (key, label, picks) in zip(data["methods"], policies, strict=True):
        assert method["key"] == key and method["label"] == label
        assert [moves.CODES[j] for j in decode(method["codes"], "u1")] == picks
    ix = decode(data["motion"], "<u2").reshape(len(ids), 75, 4)
    flags = decode(data["flags"], "u1").reshape(ix.shape)
    raw = decode(data["delivery"], "<f8")
    assert np.array_equal(np.unique(ix), np.arange(ref["motions"]["rows"]))
    assert len(raw) == ref["motions"]["rows"] and flags.max() < 2 ** len(data["reasons"])
    assert len(decode(data["metrics"], "<f4")) == 6 * len(raw)
    passes = flags == 0
    per_trial = np.where(passes, raw[ix], 0.0)
    info = ref["roles"][split]
    assert np.isfinite(per_trial).all()
    assert len(data["methods"]) == (4 if own else 26)
    if own:
        assert passes.sum() == 13968
        assert data["groups"]["validation"]["size"] == 384
    else:
        assert data["groups"]["reserved"]["size"] == 336
        assert data["groups"]["all"]["size"] == 960
    for cohort, g in data["groups"].items():
        ii = np.array(
            [i for i, r in enumerate(data["questions"]) if cohort == "all" or r["cohort"] == cohort]
        )
        assert len(ii) == g["size"]
        intervals = np.asarray(g["pair"])
        assert intervals.shape == (len(policies), len(policies), 2)
        np.testing.assert_allclose(
            intervals, -intervals.transpose(1, 0, 2)[:, :, ::-1], atol=1.0e-12, rtol=0
        )
    for key, value in (
        ("passed", passes),
        ("delivery", per_trial),
        ("motion", ix.astype(np.int32)),
    ):
        assert moves.array_key(value) == info["cycles"]["columns"][key]


def test_grid_and_sensitivities_when_cached(viewer):
    if not Path("runs/full-inputs/cycles/validation.parquet").exists():
        pytest.skip("Requires the simulation cache")
    q, d, table, _ = viewer.source("validation", None)
    row = viewer.describe(q, d["motion"], table)[0]
    assert row["axial"] == -5 and row["step"] == 0.75
    bad = d["motion"].copy()
    bad[0, 0, 0] = bad[0, 0, 1]
    with pytest.raises(ValueError, match="span_angstrom"):
        viewer.describe(q, bad, table)
    incorrect = d["delivery"].copy()
    incorrect[0, 0, 2] = 0.321
    with pytest.raises(ValueError, match="score"):
        viewer.details(q, dict(d, delivery=incorrect), table)
