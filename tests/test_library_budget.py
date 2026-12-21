from concurrent.futures import ThreadPoolExecutor
from itertools import permutations

import numpy as np
import pytest

from nanollm.gears import parts
from nanollm.library import physical, screening
from nanollm.synthesis import questions, space


@pytest.mark.parametrize(
    "scores",
    [
        [0.0, 1.0, 0.0, 1.0, 2.0],
        [1.0] * 5,
        [-1.0, -1.0, -2.0, -1.0, -1.0],
        [0.0, 1.0, 2.0, 3.0, 4.0],
    ],
)
def test_uniform_against_every_ordered_subset(scores):
    for k in range(1, len(scores) + 1):
        winners = [
            max(prefix, key=scores.__getitem__) for prefix in permutations(range(len(scores)), k)
        ]
        exact = np.bincount(winners, minlength=len(scores)) / len(winners)
        np.testing.assert_allclose(screening.random_selection(scores, k), exact, atol=1e-15)
    with pytest.raises(ValueError):
        screening.random_selection(scores, 0)


def test_order_tie_and_calls_for_center():
    cfg = physical.read(screening.PLAN)
    menu = list(range(screening.N))
    rank = {key: menu for key in (*cfg["controls"], "recommended") if key != "uniform"}
    rank["recommended"] = [1, 2, 3, 0, *menu[4:]]
    short = [0, 0, 0, 0] + [0.75] + [0.3] * 11
    choices = screening.choices(cfg, rank, short)
    assert choices["recommended_1"] == dict(index=1, extra=1)
    assert choices["recommended_4"] == dict(index=1, extra=3)
    assert choices["restricted_1"] == dict(index=0, extra=0)
    assert choices["recommended_8"] == dict(index=4, extra=7)
    assert choices["uniform_4"]["extra"] == 3.75
    scores = screening.rewards(choices, [dict(score=-i / 16) for i in menu], ["score"])
    assert scores["recommended_4"]["score"] == -1 / 16
    assert scores["uniform_1"]["score"] == np.mean(-np.arange(16) / 16)
    assert scores["uniform_16"] == scores["recommended_16"]
    with pytest.raises(ValueError, match="absent program"):
        screening.choices(cfg, dict(rank, self_play=menu[:-1] + [0]), short)


def test_first_choice_matches_nearest_and_policy():
    k = physical.read(screening.CONTROL)["k"]
    reqs = [
        space.Request(space.Window("S8-S16", 79.75 + i / 8, 0, 510, 32), 6, "delivery")
        for i in range(k)
    ]
    control = screening.neighbor_control(
        {r: [(j + i) / 32 for j in range(16)] for i, r in enumerate(reqs)}
    )
    menu = [list(range(16)), [0], [4], [3], [0]]
    fields = [[-np.log(16)] * 16, *[[0.0]] * 4]
    layout = dict(
        programs=[[j, 0, 4, 3, 0] for j in range(16)],
        actions=dict.fromkeys(("restricted", "supervised", "self_play", "recommended"), 0),
    )
    dist = dict.fromkeys(("restricted", "supervised", "self_play"), fields)
    for r in [reqs[0], space.Request(space.Window("S16-S8", 80.0, 0, 510, 32), 6, "delivery")]:
        order = screening.ranks(control, r, layout, dist, menu, "supervised")
        assert order["neighbors"][0] == control(screening.control_input(r)) == 15
        assert order["recommended"] == list(range(16))
    layout["actions"]["recommended"] = 3
    with pytest.raises(ValueError, match="one-choice"):
        screening.ranks(control, r, layout, dist, menu, "supervised")


def test_real_short_measurement_and_reuse(tmp_path):
    if not parts.REFERENCE.is_file() or not parts.LIBRARY.is_file():
        pytest.skip("Build the reference and native contacts")
    domain = space.Domain()
    req = space.Request(space.Window("S8-S16", 80.75, 0, 510, 32), 6, "delivery")
    center = list(space.CENTER)
    ref = domain.measure((req, center, {}, 2, 0.02))
    obs = questions.Observation("test", req, ref)
    mode = physical.read(screening.PLAN)["screen"]
    programs = [center, *[[c, 0, 2, 3, 0] for c in domain.cuts[1:16]]]
    path = tmp_path / "result.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = screening.measure(domain, obs, programs, mode, path, pool)
    assert len(outcomes) == 16 and outcomes[0] == ref
    assert outcomes == screening.measure(domain, obs, programs, mode, path, None)
    programs[2][2] = 1
    with pytest.raises(ValueError, match="Changed nominal"):
        screening.measure(domain, obs, programs, mode, path, None)
