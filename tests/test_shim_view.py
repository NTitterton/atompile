"""Every matrix cell, failure list and replay request must come from the tables."""

import json
from pathlib import Path

import pytest

from atompile import guide
from nanollm.rival import game
from nanollm.workshop import drive_replay, shims
from nanollm.workshop import shim_archive as archive


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import shim_view

    return shim_view


def sample(view):
    site = game.Installation(2, 0.0, 0.0, 0.0, 0.0, 0.0)
    labels = [dict(passed=[int(y != i) for y in range(8)], work=0.18) for i in range(3)] * 2
    row = archive.game_row("train", 4, site, labels)
    flags = {
        (row["id"], i, d, c): int(i == j + 4 * k)
        for i in range(3)
        for k, d in enumerate(view.game.STARTS)
        for j, c in enumerate(view.game.CASES)
    }
    return site, row, flags


def test_duplicate_choices_expand_once(view):
    s, row, flags = sample(view)
    grid = view.matrix(row, flags)
    assert not flags
    assert grid[:3] == grid[3:]
    assert grid[0] == [1] + 7 * [0]
    item = view.installation(row)
    assert item["picks"] == []
    for i, (x, z, q) in enumerate(item["machines"]):
        cmd = dict(
            machine=dict(s8_mask=0, h16_mask=963, span=x, axial=z, clock=q),
            installation=item["installation"],
            normalized=item["normalized"],
        )
        assert drive_replay.request(cmd) == (shims.choices(s)[i], s)


def test_invalid_measurements(view):
    _, row, flags = sample(view)
    key = next(iter(flags))
    with pytest.raises(ValueError, match="reading"):
        view.matrix(row, {**flags, key: 0})
    flags.pop(key)
    with pytest.raises(ValueError, match="reading"):
        view.matrix(row, flags)


def test_page_is_inert_data(view):
    markup = view.render(dict(labels=["</script><script>1</script>"]))
    assert "</script><script>1" not in markup
    assert markup.count("<script") == 2 and "__SHIMS_JSON__" not in markup
    assert "fetch(" not in markup
    assert 'src="http' not in markup
    with pytest.raises(ValueError):
        view.render(dict(values=[float("nan")]))
    with pytest.raises(ValueError):
        view.render(dict(text="x" * 1_000_001))


def test_published_matrix(view):
    archive = Path("artifacts/tables/shims")
    if (
        "shims" not in guide.read()["editions"]
        or not view.PAGE.exists()
        or any(
            not (archive / "data/measurements" / s).exists()
            for s in ("test", "train", "resolution")
        )
    ):
        pytest.skip("Retrieve Shims tables and the published page")
    data = view.payload(archive)
    page = view.PAGE.read_text()
    assert view.render(data) == page
    raw = page.split('id="measurements" type="application/json">', 1)[1].split("</script>", 1)[0]
    doc = json.loads(raw)
    for pool, kind, offset in (("deployment", "test", 0), ("training", "train", 4)):
        for i, row in enumerate(doc[pool], offset):
            site = shims.sites()[kind][i]
            assert site.vector == row["normalized"]
            assert [[b.span, b.axial, b.clock] for b in shims.choices(site)] == row["machines"]
    assert sum(len(x["panels"]) for k in ("training", "deployment") for x in doc[k]) == 592
