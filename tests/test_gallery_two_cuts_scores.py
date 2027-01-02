"""Byte order, independently recoverable scores, and isolation from the blind exercise."""

import base64
import json
import struct
from pathlib import Path

import pytest

from scripts.workshop import gallery_two_cuts_scores as packer

game = packer.game


def example():
    # Three straddling starts. Include rounding, clipping and a true five-pass zero.
    half = (2_000_000, 1, 1)
    high = (1_000_000, 1_005_000, 1_005_000)
    zero = (4, 4, 0)
    bits = 1 | (1 << 8) | (1 << 127)
    masks = [bits | (1 << (14 + k)) for k in range(5)]
    payload = b"".join(struct.pack("<III", *t) for t in (half, high, zero))
    return [[f"{mask:032x}" for mask in masks], base64.b64encode(payload).decode(), "a" * 64]


def test_export_keeps_mask_order_microelectronvolts_and_true_zero_credit():
    rec = example()
    row = packer.pack([["A", rec]], ["A"])
    raw = base64.b64decode(row["records"], validate=True)
    assert (row["robust"], row["passes"], row["credit"]) == (3, 20, 1_000_001)
    assert len(raw) == 80 + 36
    for k in range(5):
        expected = (1 << 127) | (1 << (14 + k)) | 257
        assert int.from_bytes(raw[k * 16 : k * 16 + 16], "little") == expected
    assert raw[80:] == base64.b64decode(rec[1])
    assert game.outcome(rec) == ([1, 1_000_000] + [0] * 14, 3)


def test_reject_changed_inventory_and_energy():
    rec = example()
    for words in ([], ["A", "A"], ["A", "B"], ["B"]):
        with pytest.raises(ValueError):
            packer.pack([["A", rec]], words)
    rec[0][3] = "0" * 32
    with pytest.raises(ValueError, match="energy"):
        packer.pack([["A", rec]], ["A"])


def test_pack_distinct_by_first_occurrence_and_match_grades():
    drafts = ["XY" + "0" * 14, "0XY" + "0" * 13]
    words = list(dict.fromkeys(game.fill(w, k) for w in drafts for k in game.CODES))
    assert len(words) == 28
    records = [(w, example()) for w in words]
    ref = [[game.outcome(example()) for _ in game.CODES] for _ in drafts]
    panel = packer.bundle(drafts, records, {"rule": ["00", "13"]}, {"league": [8, 12]}, ref)
    assert panel["robust"] == 84
    assert panel["check"]["rule"] == panel["check"]["oracle"] == [2_000_002, 6, 2, 0, 0]


def test_grades_never_enter_the_editor():
    blind = Path("site/two-cuts.html").read_text()
    review = Path("site/cut-results.html").read_text()
    for key in ("teeth.js", "carve.js", "tooth-camera.js", "blanks.js"):
        assert f'src="{key}"' in blind
    assert "teeth.js" not in review
    for item in ("cut-trials.js", "cut-results.js", "cut-credit.js"):
        assert item in review and item not in blind
    for name in ("teeth.js", "carve.js", "tooth-camera.js"):
        text = Path("site", name).read_text()
        assert all(t not in text for t in ("cutTrials", "cutCredit", "cut-trials.js", "fetch("))


def test_committed_report_and_inputs():
    meta = json.loads(packer.REPORT.read_bytes())
    assert meta["program"] == packer.signature(Path(packer.__file__))
    for path, stamp in meta["sources"].items():
        assert packer.signature(Path(path)) == stamp
    assert meta["launches"] == 5_637_760 and meta["starts"] == 1_127_552
    assert meta["sha256"] == packer.signature(packer.OUTPUT)
    raw = packer.OUTPUT.read_bytes()
    assert len(raw) == meta["bytes"] <= packer.LIMIT
    assert raw.startswith(packer.PREFIX) and raw.endswith(b";\n") and b"<" not in raw
    data = json.loads(raw[len(packer.PREFIX) : -2])
    assert raw == packer.PREFIX + packer.encode(data) + b";\n"
    assert set(data) == {"version", "step_fs", "loads", "sources", "panels"}
    assert data["version"] == 1 and data["step_fs"] == 20
    assert data["loads"] == [650, 787.5, 925, 1062.5, 1200] and data["sources"] == meta["sources"]
    ref = game.read("brake-results.json")
    for split, n in packer.SIZES.items():
        q = data["panels"][split]
        summary = meta["panels"][split]
        assert summary["wheels"] == n and summary["drawings"] == game.SIZES[split]
        assert len(base64.b64decode(q["records"], validate=True)) == n * 80 + 12 * summary["robust"]
        assert len(q["inspectors"]) == 12 and len(q["designers"]) == 17
        assert len(q["check"]) == 18
        for k, v in q["check"].items():
            player = ref["panels"][split]["actors"][k]
            assert v[:4] == [player[field] for field in ("credit", "robust", "best", "sole_best")]
        assert all(q[key] == summary[key] for key in ("passes", "robust", "credit"))
