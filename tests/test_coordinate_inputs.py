"""Use exactly the language prompt at inference. Reordering a menu must preserve positions."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import coordinate_inputs as coords
from nanollm.gears.turn_arrays import CODES


def prompts():
    import gzip

    with gzip.open("examples/drive/cycle-questions.jsonl.gz", "rt") as f:
        return [json.loads(r)["prompt"] for r in f]


def test_menus():
    qs = prompts()
    basic, local = coords.batch(qs, False)
    request, position = coords.batch(qs, True)
    assert basic.shape == (96, len(coords.REQUEST_FEATURES))
    assert np.array_equal(basic, request)
    assert local.shape == position.shape == (96, 75, len(coords.MOVE_FEATURES))
    assert np.array_equal(local, np.broadcast_to(local[0], local.shape))
    assert not np.array_equal(position[0], position[1])
    assert np.array_equal(local[:, :, 5:], position[:, :, 5:])
    for i, text in enumerate(qs):
        r = coords.parse(text)
        x, y, k = r.poses.T
        assert np.allclose(position[i, :, 0], (sum(r.radii) - x) / 10)
        assert np.allclose(position[i, :, 2], y / 6)
        assert k.tolist() == [0, 1, 3] * 25
        assert all(b == int(c[0]) * r.width + r.span for b, c in zip(x, CODES, strict=True))


def test_coordinate_audit():
    path = Path("reports/placement-coordinates.json")
    doc = json.loads(path.read_bytes())
    assert doc["config"] == digest(Path("configs/placement-coordinates.json"))
    assert doc["code"] == digest(Path(coords.__file__))
    assert doc["script"] == digest(Path("scripts/check_coordinates.py"))
    assert doc["states"] == digest(Path("reports/full-states.json"))
    assert doc["placements"] == doc["requests"] * 75 == 820800
    assert sum(s["requests"] for s in doc["roles"].values()) == 10944
    for r in doc["roles"].values():
        assert r["max_error"] < 1e-12
        for group in r["meshes"].values():
            counts = group["codes_per_pose"]
            assert sum(counts.values()) == group["poses"]
            assert sum(int(k) * v for k, v in counts.items()) == sum(group["poses_per_code"])
            assert group["poses_per_code"][CODES.index("102")] == group["code_102"]["poses"]


def test_invalid_fields():
    text = prompts()[0]
    for edit in [
        text + " junk",
        text.replace("Trial 220", "Trial 222"),
        text.replace("0,1,3.", "0,1,4."),
        text.replace("±0.25", "±0.35"),
        text.replace("Å.", "Å!"),
    ]:
        with pytest.raises(ValueError):
            coords.parse(edit)
