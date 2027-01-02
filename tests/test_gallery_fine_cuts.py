"""Check displayed finer records against the physics archive, including zero credit passes."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import struct
from pathlib import Path

import pytest

from scripts.workshop import gallery_fine_cuts as pack


def record():
    active = 1 | (1 << 4) | (1 << 8) | (1 << 127)
    flags = [f"{active | (1 << (20 + i)):032x}" for i in range(5)]
    values = [(2_000_000, 1, 1), (4, 3, 0), (1_000_000, 1_005_000, 1_005_000), (4, 3, 2)]
    data = base64.b64encode(b"".join(struct.pack("<III", *row) for row in values)).decode()
    return flags, data, "a" * 64


def test_packed_boundaries_and_motors():
    raw = record()
    body, scores = pack.record(raw)
    assert len(body) == 92 and int.from_bytes(body[:16], "little") == int(raw[0][0], 16)
    assert scores == {0: 1, 4: 0, 8: 1_000_000, 127: 500_000}
    assert list(scores.values()) == [
        int.from_bytes(body[i : i + 3], "little") for i in range(80, 92, 3)
    ]
    assert pack.total([scores], "speed") == [2, 1_000_001]
    assert pack.total([scores], "torque") == [2, 500_000]
    with pytest.raises(ValueError):
        pack.total([scores], "cold")


def test_one_pass_is_lost_and_a_half_unit_is_retained():
    w = "1" * 16
    masks, _, trace = record()
    flags = [f"{int(k, 16) ^ 16:032x}" for k in masks]
    data = base64.b64encode(struct.pack("<9I", 2_000_000, 1, 0, 4, 4, 4, 4, 3, 2)).decode()
    pair = {w: {"5fs": record(), "1.25fs": (flags, data, trace)}, "0" * 16: {}}
    body, stats = pack.pack(pair, [w])
    assert stats[w]["joint"] == {0: 1, 8: 2_000_000, 127: 1_000_000}
    assert body[0][0] == w and len(body[0]) == 3
    for names in ([w, w], [], ["0" * 16], [w, "0" * 16]):
        with pytest.raises(ValueError):
            pack.pack(pair, names)
    with pytest.raises(ValueError):
        pack.pack({w: pair[w]}, [w])
    pair[w].pop("5fs")
    with pytest.raises(ValueError):
        pack.pack(pair, [w])


def test_incomplete_or_invalid_work():
    flags, codes, trace = record()
    bad = base64.b64encode(struct.pack("<III", 1, 1, 2) * 4).decode()
    for block in [
        (flags[:-1], codes, trace),
        (flags, codes, trace[:-2]),
        (flags, codes[:-4], trace),
        (flags, bad, trace),
        (["g" * 32] * 5, codes, trace),
        (flags, codes + "AAAA", trace),
    ]:
        with pytest.raises(ValueError):
            pack.record(block)


def test_all_measured_records_are_present_and_in_order():
    body, note = pack.build()
    assert pack.OUTPUT.read_bytes() == body and pack.REPORT.read_bytes() == note
    meta = json.loads(note)
    assert meta["sha256"] == hashlib.sha256(body).hexdigest()
    assert body.startswith(pack.PREFIX) and body.endswith(b";\n") and b"<" not in body
    doc = json.loads(body[len(pack.PREFIX) : -2])
    assert doc["check"] == meta["check"] and set(doc["order"]) == set(pack.ROLES)
    assert meta["panels"] == dict(
        wheels=1092, starts=139776, launches=1397760, robust=74249, compared=480
    )
    source = json.loads(gzip.decompress(Path("reports/fine-cuts.json.gz").read_bytes()))
    del source["0" * 16]
    seen = 0
    for (word, *cells), expected in zip(doc["rows"], sorted(source), strict=True):
        assert word == expected
        joint = (1 << 128) - 1
        for key, token in zip(("5fs", "1.25fs"), cells, strict=True):
            flags, energies, _ = source[word][key]
            raw = base64.b64decode(token, validate=True)
            assert raw[:80] == b"".join(bytes.fromhex(v)[::-1] for v in flags)
            live = (1 << 128) - 1
            for v in flags:
                live &= int(v, 16)
            joint &= live
            assert len(raw) == 80 + 3 * live.bit_count()
            decoded = struct.iter_unpack("<III", base64.b64decode(energies, validate=True))
            for i, (s, _, u) in zip(range(80, len(raw), 3), decoded, strict=True):
                assert int.from_bytes(raw[i : i + 3], "little") == min(
                    1_000_000, (2_000_000 * u + s) // (2 * s)
                )
        seen += joint.bit_count()
    assert seen == 74249
    for name in ["site/two-cuts.html", "site/teeth.js", "site/index.html"]:
        text = Path(name).read_text()
        for key in ("fine-trials.js", "cut-steps.js", "fineTrials", "cutSteps"):
            assert key not in text
