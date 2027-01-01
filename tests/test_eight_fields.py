"""Test logical slots separately from the number of distinct successful simulations."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import eight_fields as f

d, e = f.d, f.e


def motion(active, units):
    mask = sum(1 << i for i in active)
    values = np.array([(1_000_000, k, k) for k in units], np.int64).reshape(-1, 3)
    return f.score.Result((mask,) * 5, values, "a" * 64)


def test_intersection_and_absent_drawing():
    a = motion([0, 4, 19], [11, 32, 771])
    b = motion([1, 4, 19, 127], [35, 53, 58, 900])
    result = f.quality("fine", {"5fs": a, "1.25fs": b})
    assert result["robust"] == 2 and result["credit"] == 32 + 53 + 771 + 58
    assert int(result["mask"], 16) == (1 << 4) | (1 << 19)
    assert result["score"] == result["credit"] / 256_000_000
    assert f.quality("coarse", {"20fs": a})["credit"] == 11 + 32 + 771
    for mode in f.PANELS:
        assert f.quality(mode, None) == dict(mask="0" * 32, credit=0, score=0, robust=0)
    with pytest.raises(ValueError):
        f.quality("fine", {"5fs": a})


def trajectories():
    origin = e.locked("09f32de2b39c577c28a35f71fc387b677452b10e1cfa6c6ccd46b43bf2ba6051")
    seq = {k: [["00"] * 120 for _ in range(8)] for k in e.PLAYERS}
    seq["league"][3][0] = "11"
    seq["supervised"][5][0] = "33"
    seq["fixed"][0][0] = "12"
    return dict(frames=e.paths(origin, seq)), origin


@pytest.mark.parametrize("mode,requests", [("fine", 1080), ("coarse", 7800)])
def test_every_invalid_attempt_stays_in_denominator(mode, requests):
    answers, start = trajectories()
    denied = answers["frames"]["fixed"][-1][0]
    past = {e.cycle(d.REFERENCE), e.cycle(answers["frames"]["league"][-1][0])}
    plan, words = f.layout(mode, answers, start, past, {int(denied, 4)})
    assert plan["requests"] == requests and plan["distinct"] == len(words) + 1
    assert plan["invalid"] == [denied] and denied not in words
    assert set(start) <= set(words) and d.REFERENCE in plan["historical"]
    assert f.verify_layout(mode, answers, start, plan) == words
    for key, value in [
        ("invalid", []),
        ("rotations", 0),
        ("order", ""),
        ("historical", [start[0]]),
    ]:
        with pytest.raises(ValueError):
            f.verify_layout(mode, answers, start, {**plan, key: value})
    with pytest.raises(ValueError):
        f.layout(mode, answers, start, past, {0})
    with pytest.raises(ValueError):
        f.layout(mode, answers, start, past | {e.cycle(start[0])}, set())


def test_archive_must_include_zero_and_all_resolutions():
    row = motion([1, 7], [10, 20])
    payload = {d.REFERENCE: {k: row.pack() for k in f.PANELS["fine"]}}
    out = f.decode("fine", payload, [d.REFERENCE])
    total = f.totals("fine", out)
    assert total["launches"] == total["repeats"] == 1280
    assert total["starts"] == 128 and total["robust"] == 2 and total["credit"] == 60
    assert total["counts"]["5fs"] == dict(robust=2, passed=[2] * 5)
    with pytest.raises(ValueError):
        f.totals("fine", {})
    with pytest.raises(ValueError):
        f.decode("coarse", payload, [d.REFERENCE])
    stripped = deepcopy(payload)
    del stripped[d.REFERENCE]["5fs"]
    with pytest.raises(ValueError):
        f.decode("fine", stripped, [d.REFERENCE])
    with pytest.raises(ValueError):
        f.decode("fine", payload, [])


def test_no_later_request_if_first_frame_changed():
    ans, x = trajectories()
    ans["frames"]["position"][0][2] = x[1]
    with pytest.raises(ValueError):
        f.requested(ans["frames"], x, "fine")
