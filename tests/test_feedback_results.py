"""Exercise all four treatments without touching the held-out experiment."""

import copy
import importlib
from pathlib import Path

import numpy as np
import pytest

from atompile import feedback_results as s

g, m, N = s.g, s.m, s.N


def fabricated():
    unit = s.COST
    probe = g.q.Feedback("0" * 16, 2, np.full((16, 4, 8), 100 * unit, dtype=np.int64))
    catalog = g.catalog(probe.draft)
    words = catalog[g.KNOWN + g.order(probe)[1]]
    y = np.full((len(catalog), 8), 100 * unit, dtype=np.int64)
    y[g.KNOWN :] = 120 * unit
    y[g.KNOWN] = 90 * unit
    y[g.KNOWN, 0] = 95 * unit
    y[g.KNOWN + 1] = 80 * unit
    measures = (y, np.zeros(len(y), dtype=bool), np.zeros_like(y), np.zeros_like(y))
    actions = {k: [0] * N for k in m.METHODS}
    actions["nearest"] = [1] * N
    actions["median"] = [2] * N
    for j, name in enumerate(s.GROUPS[s.MAIN]):
        actions[name] = [j] * N
    shape = {p: {k: "0" * 64 for k in m.columns(p)} for p in m.VIEWS}
    picks = dict(
        actions=actions,
        incumbent=[0] * N,
        words={k: [g.q.encode(words[v[0]])] * N for k, v in actions.items()},
        scores=shape,
        logits=N * 2 * (440 + 2 * (9 * 432 + 3 * 8)),
        testers={k: [0] * N for k in m.TESTERS},
        tester_residuals={k: "00" * (N * 8 * 4) for k in m.TESTERS},
        ties={k: 0 for k in (*m.RAW, *m.DESIGNERS)},
    )
    return probe, s.measure(0, probe, measures, picks), picks, m.validated(picks)


def test_joint_payload_and_fallback():
    obs, row, picks, probs = fabricated()
    assert len(row["records"]) == 4 and row["helpful"] == 2
    rows = [dict(row, id=i) for i in range(N)]
    result = s.grade(rows, [obs] * N, set(), picks, probs)
    main = result["primary"]
    assert main["seed"] == [0, -15, 5] and main["better"] == 960
    assert main["mean"] == pytest.approx(-10 / 3)
    assert result["methods"]["additive"]["fraction"] == 0.25
    assert result["methods"]["median"]["peak"] == 100
    assert result["methods"]["median"]["harm_if_forced"] == N
    assert result["methods"]["nearest"]["fraction"] == 1
    assert result["prompt_effect"]["plain"]["mean"] == 0
    assert result["training_effect"]["informed"]["mean"] == main["mean"]
    assert all(v["fixed"] == N and v["fixed_uniform"] == N / 8 for v in result["testers"].values())
    assert all(
        v["fixed_seven"] == 0 and v["fixed_incumbent"] == N for v in result["testers"].values()
    )
    for field in ("helpful", "oracle", "clipped"):
        altered = dict(row)
        altered[field] = -1
        with pytest.raises(ValueError):
            s.checked(altered, obs, set(), picks)
    corrupt = copy.deepcopy(row)
    corrupt["records"].append(corrupt["records"][-1])
    with pytest.raises(ValueError):
        s.checked(corrupt, obs, set(), picks)
    choices = copy.deepcopy(picks)
    choices["words"][s.GROUPS[s.MAIN][1]][0] = "1" * 16
    with pytest.raises(ValueError, match="gear"):
        s.checked(row, obs, set(), choices)


def test_both_radii_drop_together():
    left = np.zeros(N, dtype=np.int64)
    right = left.copy()
    left[:120] = s.COST
    right[480:600] = 3 * s.COST
    result = s.compare(dict(a=left, b=right), "a", "b")
    assert result["mean"] == -0.25
    assert result["radius"] == [0.25, -0.75]
    assert result["direction"] == [-1, 0, 0, 0]
    assert result["omitted"] == pytest.approx([0, -1 / 3, -1 / 3, -1 / 3])
    assert result["better"] == result["worse"] == 120 and result["tied"] == 720
    assert result["range"] == pytest.approx([-1 / 3, 0])
    assert result["offsets"] == [1, 0, 0, 0, -3, 0, 0, 0]


def test_accepted_and_fixed_testers_and_ties():
    base = np.array([[50, 10, 10, 10, 10, 10, 10, 10], [20] * 8]) * s.COST
    actual = np.array([[20, 10, 10, 10, 10, 10, 10, 10], [29] * 8]) * s.COST
    fixed = np.array([[2, 3, 3, 3, 3, 3, 3, 3], [22, 20, 25, 23, 22, 21, 22, 21]]) * s.COST
    p = np.zeros((2, 8))
    p[:, 2] = 1
    note = s.diagnostics(base, actual, fixed, p)
    assert note["fixed"] == 2 and note["fixed_incumbent"] == 0 and note["fixed_seven"] == 1
    assert note["fixed_ties"] == 1
    assert note["accepted"] == 1 and note["hard"] == 0 and note["incumbent"] == 1
    assert note["bonus_hard"] == note["bonus_soft"] == pytest.approx(10 / (2 * 150 * 2))
    assert note["bonus_incumbent"] == 0 and note["base_reward"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        s.diagnostics(base, actual, fixed, p * 0.5)


def test_offsets_and_columns_in_both_directions():
    pytest.importorskip("torch")
    study = importlib.import_module("nanollm.workshop.feedback_results")
    scopes = ((0, 1, 15), (8,), (5, 6), (12, 13)) * 64
    length = sum(4 ** len(x) for x in scopes)
    z = np.arange(length * 36, dtype="<i4").reshape(length, 36) % 1000
    panels = [s.api.Responses(0, k, scopes, z * k) for k in s.api.PHASES]
    obs = s.api.observe(panels, "1230" * 4)
    a = dict(study.site(panels, obs, set(), reverse=False))
    b = dict(study.site(panels, obs, set(), reverse=True))
    assert list(a) == list(reversed(b)) == list(range(15))
    for key in a:
        for x, y in zip(a[key], b[key], strict=True):
            np.testing.assert_array_equal(x, y)


def test_published_replay():
    path = Path("reports/load-feedback-results.json")
    if not path.exists():
        pytest.skip("Waiting for trial results")
    pytest.importorskip("torch")
    study = importlib.import_module("nanollm.workshop.feedback_results")
    read, digest = study.b.sweep.verify_file, study.digest
    info = read(path, digest(path))
    players = study.players
    picks = read(players.PICKS, info["choices"])["picks"]
    assert info["raw"] == digest(study.DETAIL)
    obs = players.inputs.observations(info["observations"])
    result = s.grade(study.stored(), obs, study.b.t.excluded(), picks, m.validated(picks))
    assert info["results"] == result
    assert result["primary"] == result["paired"][s.CONTROL]
