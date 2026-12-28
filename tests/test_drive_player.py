"""Test GPT-OSS selector action indices, physical units and offline replay."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from atompile import drive_choices as choices
from nanollm.rival import game
from nanollm.workshop import drive_player as player
from nanollm.workshop import drive_replay as replay
from nanollm.workshop import drive_selection as data


def menu(n=4):
    a = dict(s8_mask=0, h16_mask=963, span=81.5, axial=-5.75, clock=5)
    codes = tuple(choices.ordered(choices.compact(dict(a, clock=i)) for i in range(6)))
    sites = tuple(tuple(s.vector) for s in game.draw(70, count=n))
    return data.Menu("match", codes, sites, None)


@pytest.mark.parametrize("n", [4, 8])
def test_unchanged_action_and_exact_coordinates_across_formats(tmp_path, n):
    m = menu(n)
    decision = player.answer(m, "league", [2, -1, 3, 3, 0, 1], [2, 3, 1, 0, -2, -1])
    assert decision["action"] == 2 and decision["full_action"] == 1
    assert decision["prompts"] == m.questions
    result = tmp_path / "folder"
    player.save(result, decision, {"kind": "test"})
    with pytest.raises(FileExistsError):
        player.save(result, decision, {})
    assert json.loads((result / "choice.json").read_bytes()) == dict(
        decision, source=dict(kind="test")
    )
    doc = json.loads((result / "menu.json").read_bytes())
    doc["machines"].reverse()
    back = player.custom(doc)
    assert replace(back, id=m.id) == m
    for i in range(n):
        row = json.loads((result / f"request-{i}.json").read_bytes())
        design, site = replay.request(row)
        assert data.build_code(design) == m.codes[2]
        assert tuple(site.vector) == m.sites[i]
    doc.pop("normalized")
    assert player.custom(doc).questions == m.questions


def test_select_without_leaking_tester_or_labels():
    pytest.importorskip("pettingzoo")
    from nanollm.workshop.drive_duel import DESIGNER, TESTER, LiveDriveDuel

    m = player.example()
    requests = player.inputs(m)
    env = LiveDriveDuel(requests["machines"][::-1])
    try:
        _, info = env.reset(seed=17)
        assert player.from_info(info[DESIGNER]).codes == m.codes
        assert player.from_info(info[TESTER]).sites == m.sites
        assert m.units is None
        assert all("current" not in p and m.id not in p for p in m.questions)
    finally:
        env.close()


@pytest.mark.parametrize(
    "change",
    ["unknown", "ambiguous", "invalid", "few", "many", "repeated", "misaligned", "extra"],
)
def test_custom_rejects_invalid_menus(change):
    doc = player.inputs(menu())
    if change == "unknown":
        doc["machines"][0]["driver"] = 0
    elif change == "ambiguous":
        doc["machines"][0] = dict(doc["machines"][1], span=81.5)
    elif change == "invalid":
        doc["machines"][0]["h16_mask"] = 1024
    elif change == "few":
        doc["machines"] = doc["machines"][:1]
    elif change == "many":
        doc["installations"] *= 3
    elif change == "repeated":
        for k in ("normalized", "installations"):
            doc[k][1] = doc[k][0]
    elif change == "misaligned":
        doc["normalized"].reverse()
    else:
        doc["answers"] = []
    with pytest.raises(ValueError):
        player.custom(doc)


def test_refuse_labels_nan_and_wrong_answers():
    m = menu()
    a = [0.0] * 6
    with pytest.raises(ValueError):
        player.answer(replace(m, units=((0,) * 4,) * 6), "league", a, a)
    for key, z in [("unknown", a), ("direct", a[:-1]), ("base", [float("nan"), *a[1:]])]:
        with pytest.raises(ValueError):
            player.answer(m, key, z, a)
        with pytest.raises(ValueError):
            player.answer(m, key, a, z)


def test_recorded_requests_at_both_ends_for_each_policy():
    if not data.SEAL.is_file():
        pytest.skip("The two-drive selector choices are pending")
    doc = json.loads(data.SEAL.read_bytes())
    for k in data.POLICIES:
        for i in (0, 47):
            reply = player.recorded(i, k)
            assert reply["action"] == doc["choices"][k]["suffix"][i]
            assert reply["full_action"] == doc["choices"][k]["full"][i]
            assert reply["menu"]["machines"] == list(map(json.loads, doc["options"]))
            assert all(
                r["machine"] == json.loads(doc["options"][reply["action"]])
                for r in reply["requests"]
            )
    for i in (-1, 48, False):
        with pytest.raises(ValueError):
            player.recorded(i, "league")
