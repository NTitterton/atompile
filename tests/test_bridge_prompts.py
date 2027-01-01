"""All six answer tokens belong to fixed physical markers on each interaction."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import bridge_prompts as p


def test_number_format():
    assert p.vector([50, 150, -150, -50]) == "+000000 +000002 -000002 +000000"
    assert p.vector(np.array([-(10**10), 10**10])) == "-999999 +999999"
    assert p.marker([-1, [2, 3, 5], 36, 176, -4, 53], np.array([1030, 2020, 0, -1])) == (
        "-03 036 176 -004 -000053 +000010 +000020 +000000 +000000"
    )
    assert p.marker([1, [2, 7], 0, 270, 10, 4], [0] * 4).startswith("+02 000 270 +010 +000004 ")


def test_batches():
    x = [str(i) for i in range(p.a.ACTIVE)]
    rows = p.padded(x)
    assert len(rows) == 1696 and rows[:1686] == x and rows[-10:] == x[:10]
    with pytest.raises(ValueError):
        p.padded(x[:-1])
    z = p.partition()
    assert [len(rows[s]) for s in z] == [384] * 4 + [160]
    assert [v for part in z for v in rows[part]] == rows
    assert all(len(rows[part]) % p.a.BATCH == 0 for part in z)
    assert p.AT == (297, 300) and p.AT[-1] + 1 == p.USED
    assert p.LABELS == ("AB", "0123")
    assert p.source()[p.__name__] == p.digest(Path(p.__file__))


@pytest.mark.skipif(not p.a.TOKENS.exists(), reason="Await real pair markers")
def test_markers():
    doc = p.b.read(p.a.TOKENS, p.digest(p.a.TOKENS), p.a.LIMIT)
    q = p.b.locked(doc["interactions"])
    x = p.prompts(q)
    assert p.b.stamp(x) == doc["prompts"] and len(set(x)) == doc["distinct"]
    assert doc["markers"] == p.b.stamp(p.a.markers(q["features"]))
    assert sum(v["active"] for v in doc["groups"].values()) == p.a.ACTIVE
    assert sum(v["tokens"]["rows"] for v in doc["groups"].values()) == p.a.CONTEXTS
    assert all(v["source"] == p.source() for v in doc["groups"].values())
