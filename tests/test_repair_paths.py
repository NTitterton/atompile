"""A rejected proposal must leave the holding and its observations intact."""

import pytest

from atompile import repair_paths as a


def tiny():
    draft = "3" * 16
    route = a.x.Route(draft, draft)
    seen = {draft: a.s.Outcome(14, 2, "d" * 64)}
    moves = []
    for j, mask in enumerate((3, 30, 27), 1):
        order = list(range(48))
        proposal = route.propose(order, a.x.Exclusions(frozenset(), frozenset()))
        seen[proposal["target"]] = a.s.Outcome(mask, 0, "c" * 64)
        route, result = route.apply(proposal, seen)
        detail = {**proposal, **result, "installed": route.current}
        moves.append(a.action_row(5, "league", j, draft, detail, seen))
    return a.Path(draft, "league", tuple(moves), seen)


def test_three_steps():
    path = tiny()
    first = path.step(1)
    assert first["gain"] == 1 and first["loss"] == 2 and not first["accepted"]
    assert path.before(2)["current"] == path.draft == first["installed"]
    assert path.before(2)["prompt"] == path.before(1)["prompt"]
    assert not int(path.before(2)["eligible"], 16) & 1
    assert path.step(2)["accepted"]
    assert path.step(3)["starts"] == path.step(2)["starts"] == 4
    assert not path.step(3)["accepted"] and path.gain == 1
    first["tooth"] = 12
    assert path.step(1)["tooth"] == 0
    assert set(path.before(3)) == {"draft", "turn", "current", "prompt", "passed", "eligible"}
    for k in (True, 0, 4, "1"):
        with pytest.raises(ValueError):
            path.step(k)


@pytest.mark.parametrize(
    "field,value",
    [
        ("turn", 2),
        ("policy", "table"),
        ("installed", "0" * 16),
        ("prompt", "other"),
        ("parent_passed", "0" * 32),
        ("tooth", 42),
        ("eligible", "0" * 12),
        ("accepted", True),
        ("action", True),
        ("gain", True),
        ("target_passed", "0" * 32),
        ("target", None),
        ("starts", 4),
    ],
)
def test_path_must_be_consistent(field, value):
    path = tiny()
    altered = ({**path.step(1), field: value}, *path.moves[1:])
    with pytest.raises(ValueError):
        a.Path(path.draft, path.policy, altered, path.observations)


def test_limits():
    assert a.number(0) == 1168 and a.number(127) == 1295
    for invalid in (None, True, 0.0, -1, 128):
        with pytest.raises(ValueError):
            a.number(invalid)
    for invalid in (None, True, 1, 11):
        with pytest.raises(ValueError):
            a.sizes(invalid)
    counts = a.sizes(9)
    assert counts["attempts"] == dict(test=3456)
    assert counts["predictions"] == dict(first=2048, second=2112, third=2096)
    assert counts["openings"] == dict(first=640, second=640, third=640)
    for bad in (0, True, 4):
        with pytest.raises(ValueError):
            a.before(None, 2, bad)
    with pytest.raises(ValueError):
        a.before(None, 0, 1, "neighbors")
    assert counts["refinements"] == dict(proposed=3068)
    assert counts["launches"] == dict(direct=2304)
    assert counts["rotors"] == dict(geometry=10)
    item = a.s.Outcome(10, 2, "f" * 64)
    row = a.outcome(1, "0" * 16, item.pack())
    assert a.unpack(row) == item
    with pytest.raises(ValueError):
        a.unpack(dict(row, starts=0))
    with pytest.raises(ValueError):
        a.outcome(False, "0" * 16, item.pack())
    with pytest.raises(ValueError):
        a.evidence(sha256="f")
    with pytest.raises(ValueError):
        a.follow(None, 1, "unknown")
