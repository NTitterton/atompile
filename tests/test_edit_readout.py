"""Tests for separating the historical term and the GPT-OSS edit correction."""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from atombench.files import digest
from atompile import edit_readout as study
from scripts.workshop import edit_readout as work


def inputs(n=4):
    base = np.zeros((n, study.D), np.float32)
    return np.stack([base] * 3), base, np.zeros_like(base, dtype=np.int64)


def test_public_and_inspection_endpoints():
    raw, base, prior = inputs()
    base[:, 0] = 20
    raw[:] = base
    raw[0, :, 2] = 0.3
    raw[1, :, 2] = 0.1
    raw[2, :, 3] = 0.2
    prior[:, 4] = study.p.r.SCALE
    selections, correction = study.policies(raw, base, prior)
    assert tuple(selections) == study.POLICIES
    assert [v.tolist() for v in selections.values()] == [[i] * 4 for i in [0, 0, 2, 2, 4]]
    assert correction.shape == prior.shape
    assert (correction.max(1) < 1).all() and (correction.min(1) > -1).all()
    test = study.c.trained(
        "designer",
        {
            "base": base,
            **{
                f"designer-{phase}-{seed}": raw[i]
                for phase in study.PHASES
                for i, seed in enumerate(study.p.SEEDS)
            },
        },
        None,
        prior,
    )
    np.testing.assert_array_equal(selections["combined"], test["league"])


def test_first_seed_tie_and_raw_score_majority():
    x, b, h = inputs(2)
    x[0, :, 4] = 2
    x[1, :, 5] = 3
    x[2, 0, 6] = 4
    x[2, 1, 5] = 2
    out, _ = study.policies(x, b, h)
    assert out["vote"].tolist() == [4, 5]
    assert out["mean"].tolist() == [6, 5]
    assert out["difference"].tolist() == [6, 5]


def test_bounded_influence_and_translation():
    x, b, h = inputs(1)
    x[0, 0, 0] = 180
    x[1:, 0, 1] = 3
    got, a = study.policies(x, b, h)
    assert got["difference"].item() == 0 and got["bounded"].item() == 1
    assert got["bounded"].tolist() == got["combined"].tolist()
    x += 32
    again, c = study.policies(x, b, h)
    np.testing.assert_array_equal(a, c)
    assert all((again[key] == got[key]).all() for key in got)


@pytest.mark.parametrize("bad", ["seed", "dtype", "nan", "prior"])
def test_malformed_inputs(bad):
    x, b, h = inputs()
    if bad == "seed":
        x = x[:2]
    if bad == "dtype":
        b = b.astype(np.float64)
    if bad == "nan":
        x[1, 2, 3] = np.nan
    if bad == "prior":
        h = h.astype(np.float64)
    with pytest.raises(ValueError):
        study.policies(x, b, h)


def test_nontrivial_shift_and_identity():
    _, _, h = inputs(5)
    changes = np.zeros(h.shape, np.float64)
    changes[np.arange(5), np.arange(5)] = 0.75
    wins = changes > 0
    wins[0, 1] = True
    wins[4, 0] = True
    chosen = np.arange(5, dtype=np.uint8)
    for backwards in (False, True):
        result = study.offsets(h, changes, wins, chosen, backwards)
        assert result == [5, 2, 0, 0, 0]
    stats = study.summarize(result)
    assert stats["equal"] == 0 and stats["fewer"] == 4 and stats["maximum"] == 2
    with pytest.raises(ValueError, match="Offset zero"):
        study.offsets(h, changes, wins, np.roll(chosen, 1))
    changes[0, 2] = np.nan
    with pytest.raises(ValueError, match="Invalid offset"):
        study.offsets(h, changes, wins, chosen)
    with pytest.raises(ValueError):
        study.summarize([1, 3])


def test_history_stays_fixed():
    _, _, h = inputs(4)
    h[np.arange(4), np.arange(4)] = study.p.r.SCALE
    delta = np.zeros(h.shape, dtype=np.float64)
    delta[:, 2] = 0.9
    wins = h > 0
    result = study.offsets(h, delta, wins, np.arange(4, dtype=np.uint8))
    assert result == [4, 4, 4, 4]
    assert study.summarize(result)["equal"] == 3


def test_launch_labels_and_pairing():
    before = (1 << 127) | 1
    after = (before | 2, 1, before, 2, *((before,) * 44))
    cases = [(before, 1 << 127, after)] * 4
    data = [("1230",)] * 4
    seen = np.zeros((4, 128), np.uint8)
    seen[:, 0] = 1
    seen[:, 127] = 2
    panel = study.align(data, cases, ["1230"] * 4, seen)
    truth = study.outcomes(panel)
    q = study.score(truth, np.arange(4, dtype=np.uint8), np.array([1, 0, 0, 0], np.uint8))
    assert [
        q[k]
        for k in (
            "strict",
            "damaged",
            "restored",
            "lost",
            "net",
            "won_only",
            "history_only",
            "common",
        )
    ] == [1, 2, 2, 3, -1, 1, 3, 0]
    assert q["edits"] == dict(choices=4, mode=0, uses=1)
    with pytest.raises(ValueError):
        study.align(data, cases, ["0123"] * 4, seen)
    with pytest.raises(ValueError):
        study.align(data, cases, ["1230"] * 4, seen[:, ::-1])


def test_registered_plan():
    assert work.settings()["drawings"] == 2048


def test_readout_archive():
    if not work.OUT.exists() and not work.RAW.exists():
        pytest.skip("Archived decisions not yet present")
    d = json.loads(work.OUT.read_bytes())
    blob = gzip.decompress(work.RAW.read_bytes())
    assert d["protocol"] == work.PIN and d["archive"] == digest(blob)
    rec = json.loads(blob)
    assert set(rec) == set(d["policies"]) and len(rec) == 33
    for key, group in rec.items():
        item = d["policies"][key]
        a = study.c.unpacked(group["moves"], np.uint8, (study.N,))
        assert np.all(a < study.D)
        assert item["strict"] == item["won_only"] + item["common"]
        assert item["history_only"] + item["common"] == 203
        if key.endswith("/combined"):
            assert len(group["shifts"]) == study.N
            assert study.summarize(group["shifts"]) == item["offsets"]
            assert group["shifts"][0] == item["strict"]
