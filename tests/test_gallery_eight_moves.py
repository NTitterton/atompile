"""Test the trace codec independently of the model and the motion simulator."""

from pathlib import Path

import pytest

from scripts.workshop import gallery_eight_moves as gallery


def fixture():
    rows = gallery.demo.drawings()
    starts = [row["initial"] for row in rows]
    actions = {k: [["00"] * 120 for _ in range(8)] for k in gallery.e.PLAYERS}
    actions["base"][0][0] = "23"
    actions["local"][6][0] = "13"
    paths = gallery.e.paths(starts, actions)
    invalid = paths["base"][8][0]
    grades = []
    blocked = {}
    for mode, cap in (("coarse", 128_000_000), ("fine", 256_000_000)):
        # Zero credit can be valid. Use a mask spanning all 16 bytes.
        record = dict(mask=f"{(1 << 127) | 257:032x}", robust=3, credit=0, score=0.0)
        names = set(gallery.f.requested(paths, starts, mode))
        grades.append({w: dict(record) for w in names if w != invalid})
        grades[-1][starts[1]].update(credit=1, score=1 / cap)
        blocked[mode] = [invalid]
    return rows, actions, *grades, blocked


def test_codec_preserves_site_order_denials_shared_words_and_zeroes():
    rows, actions, coarse, fine, blocked = fixture()
    view = gallery.pack(rows, actions, coarse, fine, blocked)
    assert view["actions"]["base"][0] == "23" + "00" * 7
    assert view["actions"]["local"][0] == "00" * 6 + "1300"
    assert view["initial"][1] == rows[1]["initial"]
    word = rows[1]["initial"]
    assert view["coarse"][word] == [1, 3]
    assert view["fine"][word] == [1, "8" + "0" * 28 + "101"]
    assert view["coarse"]["0" * 16] == [0, 3]
    assert view["fine"]["2" + "0" * 14 + "3"] is None
    assert len(view["fine"]) == 123
    assert len(view["coarse"]) > len(view["fine"])


def test_invalid_change_or_missing_start_fails():
    rows, actions, coarse, fine, blocked = fixture()
    w = rows[0]["initial"]
    item = fine.pop(w)
    with pytest.raises(ValueError, match="inventory"):
        gallery.pack(rows, actions, coarse, fine, blocked)
    fine[w] = item
    invalid = blocked["fine"].pop()
    fine[invalid] = dict(item)
    with pytest.raises(ValueError, match="Balance"):
        gallery.pack(rows, actions, coarse, fine, blocked)


@pytest.mark.parametrize(
    "fault",
    [
        {"credit": -1},
        {"robust": 2},
        {"score": 0.5},
        {"mask": "80" * 3},
        {"credit": 6_000_001, "score": 6_000_001 / 256_000_000},
    ],
)
def test_malformed_readout(fault):
    rows, actions, coarse, fine, blocked = fixture()
    fine[rows[0]["initial"]].update(fault)
    with pytest.raises(ValueError, match="launch"):
        gallery.pack(rows, actions, coarse, fine, blocked)


def test_same_camera_without_sending_results_to_the_blind_editor():
    view = Path("site/eight-moves.html").read_text()
    editor = Path("site/two-cuts.html").read_text()
    assert "teeth.js" in editor and "teeth.js" not in view
    assert "cut-trials.js" not in view
    for name in ("tooth-camera.js", "blanks.js", "carve.js"):
        assert f'src="{name}"' in view and f'src="{name}"' in editor
        code = Path("site", name).read_text()
        assert "eightRecords" not in code and "eightFrames" not in code
    for name in ("eight-records.js", "eight-frames.js", "eight-moves.js"):
        assert f'src="{name}"' in view and name not in editor


def test_report_binds_the_grades_masks_camera_and_input_paths():
    import json

    report = json.loads(gallery.NOTE.read_bytes())
    assert report["program"] == gallery.digest(Path(gallery.__file__))
    for path, stamp in report["sources"].items():
        assert gallery.digest(Path(path)) == stamp
    assert gallery.digest(gallery.OUT) == report["sha256"]
    data = gallery.OUT.read_bytes()
    assert len(data) == report["bytes"] <= gallery.LIMIT
    assert data.startswith(gallery.PREFIX) and data.endswith(b";\n") and b"<" not in data
    d = json.loads(data[len(gallery.PREFIX) : -2])
    assert "fixture" not in d
    assert report["moves"] == 120 * 8 * 8
    assert d["result"] == report["sources"][str(gallery.e.RESULTS)]
    for name in ("main", "totals", "nominees"):
        assert report[name] == d[name]
    for name, r in report["calls"].items():
        assert r["unique"] == sum(v is not None for v in d[name].values())
