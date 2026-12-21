"""Shared workspaces for offline simulator tests."""

import pytest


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
