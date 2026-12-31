"""Score the designer and inspector with the same boundary as the sealed panel."""

import json

import numpy as np
import pytest

from atompile import inspection_duel as api

m, c = api.m, api.c
DRAFT = "2103" * 4
MARKS = "00210201" * 16


@pytest.fixture
def priors():
    rng = np.random.default_rng(34455)
    rows = np.full(api.SHAPE, 30, np.int64)
    changes = rng.integers(0, 8, api.SHAPE, dtype=np.int64)
    geometry = api.model.Prior(api.model.LOCAL, (0,) * 336)
    return api.Priors(geometry, api.r.Rates(rows, changes))


@pytest.fixture
def raw():
    rng = np.random.default_rng(41)
    return {name: rng.normal(size=(1, n)).astype(np.float32) for name, n in c.WIDTH.items()}


@pytest.mark.parametrize("shifted", [None, "1" + "0" * 127])
def test_all_phases_match_registered_decisions(priors, raw, shifted):
    request = api.question(DRAFT, MARKS, shifted=shifted)
    seen = m.state(MARKS)[None]
    design, test = priors.scores(DRAFT, seen)
    tables = {
        role: c.trained(role, raw, seen, prior)
        for role, prior in zip(c.a.ROLES, (design, test), strict=True)
    }
    for policy in api.POLICIES:
        for seed in (None,) if policy == "base" else (None, *api.SEEDS):
            player = policy if seed is None else f"{policy}-{seed}"
            values = api.select(raw, policy, seed)
            result = api.describe(request, policy, seed, values, priors)
            assert json.loads(json.dumps(result, allow_nan=False)) == result
            move = int(tables["designer"][player][0])
            checks = tables["tester"][player][0].tolist()
            assert result["designer"]["move"] == move
            assert result["designer"]["edited"] == m.g.edits(DRAFT)[move + 1]
            assert result["tester"]["checks"] == checks
            assert result["tester"]["check"] == checks[move]
            assert result["tester"]["opening"] == checks[move] // 8
            assert result["tester"]["condition"] == m.g.CONDITIONS[checks[move] % 8]
            assert all(MARKS[i] != "0" for i in checks)


def test_masked_single_pass(priors, raw):
    for k in (0, 127):
        req = api.question(DRAFT, "0" * k + "1" + "0" * (127 - k), shifted="2" * 128)
        raw["base"][0, m.D + k] = -1000
        for policy in ("base", "league"):
            result = api.describe(req, policy, None, api.select(raw, policy, None), priors)
            assert result["tester"]["checks"] == [k] * m.D
            assert result["prior"]["checks"] == [k] * m.D


def test_prior_round_trip(priors):
    params = priors.pack()
    ref = dict(protocol=m.p.PIN, full=priors.marks())
    assert api.Priors.unpack(params, ref).pack() == params
    with pytest.raises(ValueError):
        api.Priors.unpack({**params, "changes": params["seen"]}, ref)
    with pytest.raises(ValueError):
        api.Priors.unpack({**params, "seen": params["seen"][:-4]}, ref)
    params["geometry"][31] = 1
    with pytest.raises(ValueError):
        api.Priors.unpack(params, ref)


def test_ineligible_inputs(priors, raw):
    for word, initial in (
        (DRAFT, "0" * 128),
        ("4" * 16, MARKS),
        (False, MARKS),
        (DRAFT, "1" * 127),
    ):
        with pytest.raises(ValueError):
            api.question(word, initial)
    for label, seed in (
        ("base", api.SEEDS[0]),
        ("fixed", True),
        ("ensemble", None),
        ("league", float(api.SEEDS[0])),
    ):
        with pytest.raises(ValueError):
            api.required(label, seed)
    req = api.question(DRAFT, MARKS)
    for bad in (
        {**req, "edited": "0" * 16},
        {**req, "model_input": "2" * 128},
        dict(case="unknown"),
    ):
        with pytest.raises(ValueError):
            api.original(bad)
    value = raw["base"]
    for bad in (
        raw,
        {},
        {"base": value.astype(np.float64)},
        {"base": value[:, :48]},
        {"base": value * np.nan},
    ):
        with pytest.raises(ValueError):
            api.describe(req, "base", None, bad, priors)


def test_recorded_reads_only_request_and_scores(monkeypatch, raw, priors):
    db = object()

    def mock(source, index, case):
        assert (source, index, case) == (db, 2047, "shifted")
        return dict(draft=DRAFT, seen=MARKS, model_input="1" * 128, logits=raw)

    monkeypatch.setattr(m, "readout", mock)
    out = api.recorded(db, 2047, case="shifted", priors=priors)
    assert out["index"] == 2047
    assert out["request"] == api.question(DRAFT, MARKS, shifted="1" * 128)
    assert not set(out) & {"after", "caught", "passed", "result"}
