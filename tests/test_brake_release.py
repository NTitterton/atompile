"""The public one-game decoder must choose exactly the filed markers."""

import json

import numpy as np
import pytest

from atompile import brake_duel as api

c, p, d = api.c, api.p, api.d
WORD = "X00Y002311200000"


@pytest.mark.parametrize("split", ["train", "test", "repeat"])
def test_bounds(split):
    n = d.SIZES[split]
    for i in range(n):
        j, v, t = api.group(split, i)
        block = range(n)[p.sections(split)[j]][v]
        assert block[t] == i
        assert len(block) == (8 if split == "repeat" and i >= 112 else p.GROUP)
        assert block.start % 16 == 0
    for bad in (-1, False, n, str(n)):
        with pytest.raises(ValueError):
            api.group(split, bad)


def test_padding_of_new_and_stored_words():
    train = json.loads(d.PLAN.read_bytes())["drafts"]["train"]
    for w in [WORD, *train[:16]]:
        rows = api.padding(w, train)
        assert rows[0] == w and len(rows) == len(set(rows)) == 16
    with pytest.raises(ValueError):
        api.padding("?", train)
    with pytest.raises(ValueError):
        api.padding(WORD, train[:-1])


def test_marker_alignment_all_policies_and_inspectors():
    rng = np.random.default_rng(9021)
    n = 6
    preds = {key: rng.standard_normal((n, 32), dtype=np.float32) for key in p.names()}
    for v in preds.values():
        v[0] = preds["base"][0]
    tables = c.forecasts(preds)
    for i in range(n):
        for stage in api.POLICIES:
            for seed in [None] if stage == "base" else [None, *p.SEEDS]:
                label = stage if seed is None else f"{stage}-{seed}"
                result = api.choose(
                    WORD, stage, seed, {k: preds[k][i] for k in api.required(stage, seed)}
                )
                pick = result["designer"]
                assert pick["probabilities"] == tables["designer"][label][i]
                assert pick["answer"] == d.ACTIONS[pick["marker"]]
                assert pick["completed"] == d.complete(WORD, pick["answer"])
                if stage == "base":
                    assert "inspector" not in result
                else:
                    q = result["inspector"]
                    assert q["probabilities"] == tables["inspector"][label][i]
                    assert q["opening"] == q["marker"]
                    if i == 0:
                        assert q["opening"] == 0 and pick["answer"] == "00"
                        assert q["probabilities"] == [p.SCALE // 16] * 16


def test_reject_invalid_roles_and_logits():
    for pair in [("base", p.SEEDS[0]), ("other", None), ("league", True), ("supervised", 2)]:
        with pytest.raises(ValueError):
            api.required(*pair)
    for data in (
        {},
        {"base": np.zeros(32)},
        {"base": np.zeros(16, np.float32)},
        {"base": np.full(32, np.inf, np.float32)},
    ):
        with pytest.raises(ValueError):
            api.choose(WORD, "base", None, data)


def test_actual_logits_when_available():
    if not p.PRED.is_file():
        pytest.skip("Awaiting adapter readouts")
    doc = json.loads(p.PRED.read_bytes())
    raw = d.read(p.RAW, doc["archive"], c.LIMIT, packed=True)
    rows = json.loads(d.PLAN.read_bytes())["drafts"]
    for split in ("test", "repeat"):
        inputs = c.unpack(raw, split)
        for i in [0, 16, d.SIZES[split] - 1]:
            values = {k: inputs[k][i] for k in api.required("league", None)}
            result = api.choose(rows[split][i], "league", None, values)
            api.check(result, doc, split, i)
            result["inspector"]["opening"] = -1
            with pytest.raises(ValueError):
                api.check(result, doc, split, i)
