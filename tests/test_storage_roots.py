"""A snapshot may move between stores. Missing pieces cannot come from another disk."""

from pathlib import Path

import pytest

from atompile.storage import Storage, folders


def test_paths(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "part").mkdir(parents=True)
    (b / "other").mkdir(parents=True)
    assert folders(a, []) == a
    paths = folders(a, [b])
    assert paths / "part" == a / "part"
    assert paths / "other/data/trials" == b / "other/data/trials"
    (b / "part").mkdir()
    with pytest.raises(ValueError, match="found 2"):
        paths / "part/data"
    with pytest.raises(ValueError, match="found 0"):
        paths / "absent"
    (a / "a.txt").write_text("data")
    with pytest.raises(ValueError, match="directory"):
        paths / "a.txt"
    for roots in [(a, a), (a, a / "a.txt"), ()]:
        with pytest.raises(ValueError, match="distinct"):
            Storage(*roots)


@pytest.mark.parametrize(
    "key", ["..", "/tmp", "", ".", "./test", "part/../other", "a/b/", "a//b", "a\\b", Path("a")]
)
def test_reject_path(tmp_path, key):
    store = Storage(tmp_path)
    with pytest.raises(ValueError, match="Invalid"):
        store / key


def test_links(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "gear").mkdir(parents=True)
    b.mkdir()
    (b / "gear").symlink_to(b / "missing", target_is_directory=True)
    (a / "gear" / "data").symlink_to(b, target_is_directory=True)
    with pytest.raises(ValueError, match="linked"):
        Storage(a, b) / "gear"
    with pytest.raises(ValueError, match="link"):
        Storage(a) / "gear/data/test"
