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


def test_split_release_pair(monkeypatch, tmp_path, extra_experiment_roots, release_pair):
    monkeypatch.chdir(tmp_path)
    home, other = tmp_path / "artifacts/experiments", tmp_path / "other"
    extra_experiment_roots[:] = [other]
    (home / "one-tooth").mkdir(parents=True)
    other.mkdir()
    with pytest.raises(ValueError, match="found 0"):
        release_pair("one-tooth", "tooth-repairers")
    (other / "tooth-repairers").mkdir()
    assert release_pair("one-tooth", "tooth-repairers") == (
        home / "one-tooth",
        other / "tooth-repairers",
    )
    (other / "one-tooth").mkdir()
    with pytest.raises(ValueError, match="found 2"):
        release_pair("one-tooth", "tooth-repairers")


def test_release_snapshot(monkeypatch, tmp_path, extra_experiment_roots, release_snapshot):
    monkeypatch.chdir(tmp_path)
    home, other = tmp_path / "artifacts/experiments", tmp_path / "other"
    extra_experiment_roots[:] = []
    name = "machine-practice"
    with pytest.raises(pytest.skip.Exception):
        release_snapshot(name)
    other.mkdir()
    extra_experiment_roots[:] = [other]
    with pytest.raises(ValueError, match="found 0"):
        release_snapshot(name)
    (other / name).mkdir()
    assert release_snapshot(name) == other / name
    (home / name).mkdir(parents=True)
    with pytest.raises(ValueError, match="found 2"):
        release_snapshot(name)
