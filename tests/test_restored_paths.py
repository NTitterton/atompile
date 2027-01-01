"""Validate formula, carbon indices, file boundaries and traversal agreement."""

import gzip
import json

import pytest

from atompile import restored_paths as r
from scripts.workshop import restored_paths as scan


def dummy():
    # Remove 30 sites in five pieces and restore a sixth piece containing six sites.
    rows = [[-1, list(range(6 * i, 6 * i + 6)), 7, 200, -3, 256] for i in range(r.REMOVALS)]
    rows.extend(
        [[1, list(range(120 + 6 * i, 126 + 6 * i)), 12, 140, -5, 0] for i in range(r.RESTORES)]
    )
    return dict(chains=rows, conflicts=[], touches=[], ppm=[x[-1] for x in rows])


def test_original():
    cfg = r.config()
    assert cfg["net_loss"] == dict(carbon=24, hydrogen=8, carbon_bonds=44)
    assert sum(r.SIZES.values()) == r.COUNT
    assert cfg["parent_mass_mDa"] - 24 * 12011 - 8 * 1008 == r.MASS == 121998151
    assert len(scan.batches(range(r.COUNT))) == 269


def test_addition_and_deletion_cost():
    x = dummy()
    p = r.panel(x)
    assert len(p.labels) == 2
    assert p.fixed()[p.index[0, 0]] < 0
    assert p.fixed()[p.index[0, -1]] == 0
    x["chains"][-1][-1] = 10
    with pytest.raises(ValueError):
        r.panel(x)
    x["ppm"][-1] = 10
    new = r.panel(x)
    assert new.fixed()[new.index[0, -1]] > 0


def test_restore_on_parent():
    f = dummy()
    action = [0, 1, 2, 3, 4, 0]
    assert r.sites(list(range(120, 126)), f, action) == list(range(30))
    with pytest.raises(ValueError):
        r.sites([120], f, action)
    for key in ("touches", "conflicts"):
        bad = {**f, key: [[2, 0]]}
        with pytest.raises(ValueError):
            r.paths(bad, action)
    f["chains"][2][1][0] = 0
    with pytest.raises(ValueError):
        r.paths(f, action)


@pytest.mark.parametrize(
    "action",
    [
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4, 77],
        [0, 1, 2, 3, 20, 0],
        [-1, 0, 1, 2, 3, 0],
        [0, 1, 1, 2, 3, 1],
        [0, 1, 3, 2, 4, 0],
        [0, 1.0, 2, 3, 4, 0],
        [0, 1, 2, 3, 4, True],
    ],
)
def test_malformed_paths(action):
    with pytest.raises(ValueError):
        r.paths(dummy(), action)


def test_archive_bounded(tmp_path):
    f = tmp_path / "rows.json.gz"
    body = gzip.compress(r.encode([1] * 5000), mtime=0)
    scan.save(f, body, 2000)
    with pytest.raises(ValueError):
        r.read(f, r.digest(f), 2000, True)
    assert len(r.read(f, r.digest(f), 20000, True)) == 5000
    with pytest.raises(ValueError):
        scan.save(f, body, 2000)
    alias = tmp_path / "other"
    alias.symlink_to(f)
    with pytest.raises(ValueError):
        r.read(alias, r.digest(f), 20000, True)


def test_both_scans_agree(tmp_path):
    action = [1, 2, 3, 4, 5, 6]
    f = dummy()

    def put(mode, status):
        data = [dict(paths=action, status=status)]
        loc = scan.location(tmp_path, mode, 0)
        loc.parent.mkdir(exist_ok=True)
        loc.write_bytes(r.encode(dict(study="version", chunk=0, rows=data, sha256=r.stamp(data))))

    for mode in scan.MODES:
        put(mode, "imbalance")
    assert scan.collect(tmp_path, f, [action], "version")[0]["paths"] == action
    put("repeat", "cap clearance")
    with pytest.raises(ValueError, match="Different spring"):
        scan.collect(tmp_path, f, [action], "version")
    put("repeat", "unknown")
    with pytest.raises(ValueError, match="Unexplained"):
        scan.collect(tmp_path, f, [action], "version")
    put("repeat", "imbalance")
    wrong = scan.location(tmp_path, "repeat", 0)
    content = json.loads(wrong.read_bytes())
    content["rows"][0]["status"] = "terminal carbon"
    wrong.write_bytes(r.encode(content))
    with pytest.raises(ValueError, match="Changed block"):
        scan.collect(tmp_path, f, [action], "version")


@pytest.mark.skipif(not r.LIST.is_file(), reason="Awaiting both traversals")
def test_release():
    features, rows = r.locked(r.digest(r.LIST))
    assert len(rows) == 34319 and len(features["chains"]) == 97
    assert r.stamp(features) == scan.FEATURES
    assert r.stamp(r.enumerate_moves(features)) == scan.ORDER
