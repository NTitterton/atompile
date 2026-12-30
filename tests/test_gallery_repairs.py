"""Keep complete coordinate transfers and credit only the original motion results."""

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.workshop import gallery_repairs as r

GEOMETRY = "8339ee0e553e2617bb895615b3386fc907b02a301cf9c0e9aac61c04fa4ef99e"


def test_protocol():
    s = r.config()
    assert s["groups"][r.edit.NAME] == list(r.edit.api.NAMES)
    assert s["groups"][r.trims.NAME] == ["both-33", "mean-30", "weakest-31"]
    assert s["comparisons"][r.edit.api.PRIMARY] == 42
    assert s["sources"][str(r.movie.OUT)] == r.digest(r.movie.OUT)


def test_local_indices():
    atoms = SimpleNamespace(numbers=np.array([6, 6, 1, 1]), xyz=np.zeros((4, 3)))
    variant = SimpleNamespace(retained=np.array([1, 4, 8]), part=SimpleNamespace(atoms=atoms))
    pos = r.mapping(variant, variant.part, atoms.numbers, [10, 11, 12, 13])
    assert pos == {1: (0, 10), 4: (1, 11)}
    nxt = {1: (0, 10), 7: (1, 14)}
    result = r.exchange(pos, nxt, [4], [7])
    assert result == dict(
        parent=r.PARENT, removed=[dict(carbon=4, index=1)], restored=[dict(carbon=7, index=1)]
    )
    for bad in ({1: (0, 19), 7: (1, 14)}, pos, {}):
        with pytest.raises(ValueError):
            r.exchange(pos, bad, [4], [7])
    with pytest.raises(ValueError):
        r.exchange(pos, nxt, [4, 4], [7, 7])
    variant.retained[0] = 5
    with pytest.raises(ValueError):
        r.mapping(variant, variant.part, atoms.numbers, [10, 11, 12, 13])


def test_rebuild_with_cad():
    if not r.trims.f.parts.REFERENCE.exists():
        pytest.skip("Need the original CAD for a full comparison")
    cfg = r.config()
    obj = r.geometry(cfg, {k: r.inputs(k, cfg, False) for k in r.SOURCES})
    assert obj["base"] == 18910 and r.movie.sha(r.encode(obj)) == GEOMETRY


def test_assembled_extension():
    if not r.RECEIPT.exists():
        pytest.skip("Awaiting both independent launch trials")
    rec = json.loads(r.RECEIPT.read_bytes())
    raw = r.OUTPUT.read_bytes()
    assert rec["script"] == r.digest(Path(r.__file__))
    assert rec["sha256"] == r.movie.sha(raw) and rec["bytes"] == len(raw)
    assert raw.startswith(r.PREFIX) and raw.endswith(b";\n") and b"<" not in raw
    obj = json.loads(raw[len(r.PREFIX) : -2])
    film = obj.pop("motion")
    sources = obj.pop("sources")
    assert all(r.digest(Path(k)) == v for k, v in sources.items())
    assert rec["geometry"] == r.movie.sha(r.encode(obj)) == film["geometry"] == GEOMETRY
    assert rec["drawings"] == 7 and rec["runs"] == 14
    assert film["plan"] == r.PIN
    assert len(base64.b64decode(obj["xyz"], validate=True)) == 24 * len(
        base64.b64decode(obj["z"], validate=True)
    )
    assert film["designs"].keys() == obj["designs"].keys()
    count = 0
    for name, clip in film["designs"].items():
        row = obj["designs"][name]
        assert clip["passing"] == clip["speed"] + clip["torque"]
        assert set(clip["trials"]) == set(r.movie.TRIALS)
        count += sum(len(trial["samples"]) for trial in clip["trials"].values())
        if "edit" in row:
            change = row["edit"]
            expected = 8 if name == r.edit.api.LEARNED else 6
            assert len(change["removed"]) == len(change["restored"]) == expected
    assert count == rec["samples"]
