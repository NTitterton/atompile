"""Independent checks of the repeat-panel static gallery inputs."""

import base64
import copy
import gzip
import hashlib
import json
import struct
from pathlib import Path

import pytest

from scripts.workshop import gallery_rim_order as survey


def test_rebuild_and_separation():
    body, receipt = survey.build()
    assert body == survey.OUTPUT.read_bytes()
    assert receipt == survey.REPORT.read_bytes()
    meta = json.loads(receipt)
    assert hashlib.sha256(body).hexdigest() == meta["sha256"]
    assert meta["panels"] == dict(
        wheels=1129, starts=144512, launches=1445120, robust=82834, coarse=88313
    )
    assert body.startswith(survey.PREFIX) and body.endswith(b";\n") and b"<" not in body
    assert len(body) == meta["bytes"] < survey.LIMIT
    source = Path("site/cut-results.html").read_text()
    for name in ("rim-fields.js", "rim-order.js", "rim-order.css"):
        assert source.count(name) == 1
        for file in ("two-cuts.html", "index.html", "teeth.js", "blanks.js"):
            assert name not in Path("site", file).read_text()


def load(name):
    return json.loads(gzip.decompress(Path("reports", name + ".json.gz").read_bytes()))


def reconstruct(data):
    masks, encoded, _ = data
    bits = [int(x, 16) for x in masks]
    good = [j for j in range(128) if all(m >> j & 1 for m in bits)]
    energy = dict(
        zip(good, struct.iter_unpack("<III", base64.b64decode(encoded, validate=True)), strict=True)
    )
    credit = {j: min(1_000_000, (2_000_000 * w + s) // (2 * s)) for j, (s, _, w) in energy.items()}
    result = b"".join(bytes.fromhex(m)[::-1] for m in masks) + b"".join(
        q.to_bytes(3, "little") for q in credit.values()
    )
    return result, energy, credit


def test_little_endian_starts_and_work():
    doc = json.loads(survey.OUTPUT.read_bytes()[len(survey.PREFIX) : -2])
    fine = load("brake-refined") | load("rim-survey")
    uniform = {t: reconstruct(r)[1] for t, r in fine["0" * 16].items()}
    reference = uniform["5fs"].keys() & uniform["1.25fs"].keys()
    assert len(reference) == 78
    scores = {}
    earlier = {}
    coarse = dict(load("brake-rims"))
    assert [w[0] for w in doc["rows"]] == sorted(coarse) == sorted(fine)
    for w, x, y, totals in doc["rows"]:
        credit = reconstruct(coarse[w])[2]
        earlier[w] = (-len(credit), -sum(credit.values()), w)
        sums = []
        shared = set(range(128))
        fields = []
        points = {}
        for key, token in (("5fs", x), ("1.25fs", y)):
            b, e, c = reconstruct(fine[w][key])
            assert base64.b64decode(token, validate=True) == b
            shared.intersection_update(e)
            fields.extend((uniform[key], e))
            for j, n in c.items():
                points[j] = points.get(j, 0) + n
        for v in fields:
            sums.extend(sum(v[j][i] for j in shared & reference) for i in (2, 0))
        assert sums == totals
        scores[w] = (-len(shared), -sum(points[j] for j in shared), w)

    order = sorted((w for w in scores if w.count("0") == 14), key=earlier.__getitem__)
    rank = sorted(order, key=scores.__getitem__)
    assert len(rank) == 1080 and len(set(order[:24]) & set(rank[:24])) == doc["overlap"] == 2
    assert sum(scores[w][0] < -82 for w in order[24:]) == doc["outside"] == 4
    assert [
        (order.index(w) + 1, rank.index(w) + 1)
        for w in (doc["labels"][n] for n in ("full", "matched", "search", "learned"))
    ] == [(395, 1), (215, 2), (18, 6), (508, 526)]
    assert rank.index(order[0]) == 425
    for end, entry in doc["limits"].items():
        assert entry == min(order[: int(end)], key=scores.__getitem__)


def test_shared_control_and_order():
    docs = survey.sources()
    survey.inventory(docs)
    old = docs["rim-survey.json.gz"]
    broken = copy.deepcopy(old[survey.REF])
    broken["1.25fs"][0][0] = "0" * 32
    with pytest.raises(ValueError, match="shared control"):
        survey.inventory(docs | {"rim-survey.json.gz": old | {survey.REF: broken}})
    with pytest.raises(ValueError, match="shared control"):
        survey.inventory(docs | {"rim-survey.json.gz": dict(list(old.items())[:-1])})
    with pytest.raises(ValueError, match="archives|measurements"):
        survey.inventory(docs | {"brake-rims.json": {"archive": "x"}})
    with pytest.raises(ValueError, match="shared"):
        survey.shared({}, {}, set())
    # The two products differ by exactly one at a scale beyond binary64 integer precision.
    n = 23_000_000_000
    assert survey.shared({0: (n - 1, n)}, {0: (n, n + 1)}, {0})[1]
    assert not survey.shared({0: (n, n + 1)}, {0: (n - 1, n)}, {0})[1]
    assert survey.ratings(["b", "c", "a"], {"a": (74, 1), "b": (74, 1), "c": (74, 2)}) == [
        "c",
        "a",
        "b",
    ]
