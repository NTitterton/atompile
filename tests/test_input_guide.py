"""The offline source picker must describe exactly the inputs of version 1."""

import json
from copy import deepcopy

import pytest

from atompile import selection
from scripts import input_guide as guide


@pytest.fixture(scope="module")
def info():
    return guide.payload(guide.PAGE.read_bytes()), guide.lock()


def test_file_totals_and_exact_body(info):
    data, refs = info
    receipt = guide.check()
    assert receipt["payload"] == guide.PAYLOAD
    assert receipt["objects"] == 2404 and receipt["verified_bytes"] == 2_268_438_651_571
    assert len(data["objects"]) == 2585
    assert sum(len(v) == 2 for v in data["objects"]) == 181
    sums = guide.verify(data, *refs)
    assert sum(q["examined"] for q in sums.values()) == 632_130_285
    assert sum(q["sampled_out"] for q in sums.values()) == 596_101_369
    assert sum(q["invalid_geometry"] for q in sums.values()) == 3
    assert sum(q["frames"] for q in sums.values()) == 36_028_913
    assert sum(q["atoms"] for q in sums.values()) == 1_217_739_432
    assert sum(q["view_bytes"] for q in sums.values()) == 26_325_568_594
    assert sum(q["side_bytes"] for q in sums.values()) == 5_243_801_735
    assert sums["moore"]["verified_bytes"] == 131_712_399 and sums["moore"]["frames"] == 0
    text = guide.PAGE.read_bytes()
    assert text.count(guide.OPEN) == 1 and text.count(b"<script") == 2
    assert b"script src=" not in text and b"fetch(" not in text
    assert b"default-src 'none'" in text and guide.PLACEHOLDER not in text


@pytest.mark.parametrize(
    ("name", "count", "size"),
    [
        ("all", 2404, 2_268_438_651_571),
        ("demo", 4, 62_323_454),
        ("carbon", 14, 1_433_609_790),
        ("machine", 1, 131_712_399),
        ("partial", 43, 200_324_633_159),
    ],
)
def test_presets(info, name, count, size, tmp_path):
    data, (book, chosen, _, _) = info
    keys = set(data["presets"][name]) if name != "all" else set(chosen.by_key)
    entries = [v for v in data["objects"] if v[0] in keys]
    assert len(entries) == count and all(len(v) == 13 for v in entries)
    item = selection.manifest(book, [v[1] for v in entries])
    assert item["bytes"] == size
    if name == "all":
        assert item == data["selection"]
        assert item["mode"] == "omit" and len(item["keys"]) == 181
    else:
        assert item["mode"] == "include" and set(item["keys"]) == keys
    target = tmp_path / "inputs.json"
    target.write_bytes(guide.encode(item))
    assert set(selection.read(book, target).by_key) == keys


def test_changes_fail_closed(info, tmp_path):
    data, refs = info

    def change(where, key, bad):
        edited = deepcopy(data)
        edited[where][0][key] = bad
        with pytest.raises(ValueError):
            guide.verify(edited, *refs)

    change("sources", "credit", "author")
    change("sources", "origin", "https://example.net")
    change("objects", 2, 0)
    change("objects", 5, "x" * 64)
    change("objects", 9, -1)
    changed = deepcopy(data)
    twins = [v for v in changed["objects"] if len(v) == 13 and v[0].startswith("pcq-pm6/")]
    twins[0][11] += 1
    twins[1][11] -= 1
    guide.verify(changed, *refs)
    with pytest.raises(ValueError, match="file-level"):
        guide.render(changed)
    missing = deepcopy(data)
    next(v for v in missing["objects"] if len(v) == 2).append(1)
    with pytest.raises(ValueError, match="Unverified"):
        guide.verify(missing, *refs)
    path = tmp_path / "other.html"
    path.write_bytes(guide.PAGE.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Mismatched page"):
        guide.check(path, guide.REPORT)
    path.write_bytes(guide.PAGE.read_bytes())
    note = tmp_path / "fake.json"
    note.write_bytes(guide.encode(json.loads(guide.REPORT.read_bytes()) | {"bytes": 1000}))
    with pytest.raises(ValueError, match="Mismatched page"):
        guide.check(path, note)
