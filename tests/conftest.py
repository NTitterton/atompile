"""Shared workspaces for offline simulator tests."""

import os
from pathlib import Path

import pytest


@pytest.fixture
def extra_experiment_roots():
    """Use the same optional drives for both restoration and release checks."""
    paths = os.environ.get("ATOMPILE_EXPERIMENTS_EXTRA", "")
    return [Path(x) for x in paths.split(os.pathsep) if x]


@pytest.fixture
def release_snapshot(extra_experiment_roots):
    """Locate a single optional release, including a user-supplied secondary disk."""
    from atompile import integrity, storage

    def locate(name):
        primary = Path("artifacts/experiments")
        extra = extra_experiment_roots
        published = name in integrity.SUPPLEMENTS or name in integrity.HEADS
        roots = [primary] if primary.is_dir() else []
        if (not extra or not published) and not any(
            (path / name).exists() for path in (*roots, *extra)
        ):
            pytest.skip(f"Download {name} to exercise the public snapshot")
        return storage.Storage(*roots, *extra) / name

    return locate


@pytest.fixture
def release_pair(extra_experiment_roots):
    from atompile import integrity, storage

    def locate(data, adapters):
        primary = Path("artifacts/experiments")
        extra = extra_experiment_roots
        registered = data in integrity.SUPPLEMENTS and adapters in integrity.HEADS
        if not extra or not registered:
            # Local copies are optional. An explicit split-store check should
            # nevertheless fail on a missing member of a published pair.
            for name in (data, adapters):
                if not any((root / name).exists() for root in (primary, *extra)):
                    pytest.skip(f"Local copies of {data} and {adapters} needed")
        folders = storage.folders(primary, extra)
        return folders / data, folders / adapters

    return locate


@pytest.fixture
def mount_cad(tmp_path, monkeypatch):
    """Give a live player the same private CAD reference as the command-line worker."""
    from nanollm.gears import parts, turn_live

    def clear():
        # Both caches use a relative path, so they must not survive a workspace change.
        turn_live.grid_for.cache_clear()
        parts.cad.cache_clear()

    def setup(brief):
        turn_live.setup(tmp_path, brief.mesh)
        clear()
        monkeypatch.chdir(tmp_path)

    yield setup
    clear()
