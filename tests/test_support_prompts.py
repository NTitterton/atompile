"""Marker and presentation invariants for the GPT-OSS support players."""

from __future__ import annotations

from copy import deepcopy

import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import support_prompts as e


def feature():
    return dict(
        cuts=[[n, j, 251, -4, 21] for j, n in enumerate((8, 8, 3, 5, 8))],
        fills=[[8, 200 + j, 251, 5, 105] for j in range(4)],
        twists_udeg=[36002] * 8,
    )


def test_rotations():
    x = feature()
    for shift in range(4):
        body = e.question(x, shift)
        assert f"A 08 {200 + shift} 251 +005 00105" in body
        assert f"D 08 {200 + (shift + 3) % 4} 251 +005 00105" in body
        assert "08 004 251 -004 00021" in body
    assert len(e.ASK) == len(e.AT) == 5
    assert len(e.OPTIONS) == 5 and e.AT[-1] + 1 == e.USED


@pytest.mark.parametrize("change", ["solution", "short", "precision", "height", "bool"])
def test_malformed_inputs(change):
    x = deepcopy(feature())
    if change == "solution":
        x["answers"] = [1, 2, 3, 4]
    elif change == "short":
        x["cuts"].pop()
    elif change == "precision":
        x["cuts"][1][-1] = 0.0001
    elif change == "bool":
        x["twists_udeg"][5] = True
    else:
        x["fills"][2][3] = -501
    with pytest.raises(ValueError):
        e.question(x, 0)


def test_support_partitions():
    for n in range(4, 513, 4):
        parts = e.partition(n)
        rebuilt = [v for s in parts for v in range(n)[s]]
        assert rebuilt == list(range(n))
        assert all(0 < (s.stop - s.start) * 4 <= 384 and (s.stop - s.start) % 4 == 0 for s in parts)
    for n in (True, 0, 20.0, 97, 516):
        with pytest.raises(ValueError):
            e.partition(n)


def test_cached_token_receipt():
    if not e.p.TOKENS.is_file():
        pytest.skip("Waiting for real menu tokens")
    p = e.p
    doc = p.inventory.read(p.TOKENS, e.digest(p.TOKENS), p.LIMIT)
    q, _ = p.locked(doc["questions"], doc["training"])
    for mode, group in doc["groups"].items():
        size = sum(entry["tokens"]["rows"] for entry in group.values())
        assert size == 4 * len(q["panels"][mode])
        assert all(
            entry["tokens"]["queries"] == 5
            and entry["tokens"]["used"] == 351
            and entry["source"] == e.source()
            for entry in group.values()
        )
