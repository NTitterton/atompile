"""Reconstruct headline training checks directly from the sealed reports."""

import hashlib
import math
from collections import Counter

import pytest

from nanollm.workshop import pattern_teacher as t

SHA = "1a5165285e2e77221acd2ad34ef4ffadf22611f9166fc7fc25557d8438b887e5"
TRAIN = "7090e12a26cca2ef09bec6ae3c4a0e888b1999feb360f80321c8961b15b615ad"


def test_scope_arithmetic():
    plan = t.sweeps.verify_file(t.sweeps.f.REPORTS["train"], TRAIN)
    counts = Counter()
    for i, v in enumerate(plan["rows"]):
        assert v["site"] == i
        counts.update(v["scopes"])
        n = sum(4 ** int(k) * total for k, total in v["scopes"].items()) * 38
        assert v["readings"] == n and v["bytes"] == 512 + 4 * n
    assert counts == {"2": 1003, "3": 15381}
    assert plan["readings"] == sum(v["readings"] for v in plan["rows"]) == 38016416
    assert plan["size"] == sum(v["bytes"] for v in plan["rows"]) == 152098432
    assert sum(plan["failures"].values()) == 0 and plan["clipped"] == 32


def test_teachers():
    note = t.restore(SHA)
    assert note["training"] == TRAIN
    s = note["solutions"]
    labels = s["targets"]
    words = [v["word"] for v in labels]
    assert len(set(words)) == s["unique"] == 134
    assert all(w[:8] != w[8:] for w in words)
    assert sum(y["missed"] + y["clipped"] + y["skipped"] for y in labels) == 0
    assert math.sqrt(
        sum(v["cost"] for v in labels) / (len(labels) * 8 * t.c.DENOM)
    ) == pytest.approx(171.98636, abs=1e-5)
    counts = Counter(len(set(words[k : k + 16])) for k in range(0, 1024, 16))
    assert counts == {1: 17, 2: 24, 3: 17, 4: 6}
    assert (
        sum(
            v != w
            for i, (v, w) in enumerate(zip(words[:-1], words[1:], strict=True))
            if i % 16 != 15
        )
        == 76
    )
    by_register = {k: set() for k in range(8)}
    for i, w in enumerate(words):
        reg = i // 16 % 8
        by_register[reg].add(w)
        assert s["register"][str(reg)]["word"] != w
    assert sum(map(len, by_register.values())) == 134
    assert sum(v["cost"] for v in s["register"].values()) / (1024 * 8 * t.c.DENOM) == pytest.approx(
        30125.16511, abs=1e-5
    )
    assert len(set(note["controls"]["nearest"])) == 58
    assert (
        hashlib.sha256(t.a.WRITE([[int(d) for d in w] for w in words])).hexdigest()
        == "35eb1e723e2dc4ca62fb53b76301cd45faf7059f97b5e1bf89deebda67a8085b"
    )
