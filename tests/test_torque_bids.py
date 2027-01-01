"""Off-grid transfer, opposite-order checks, synthetic targets and public replay."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from atompile import torque_bids as t

PLAN = "243f7c3841a67a26a23a559be0e7aac1e06ac22ce18ffb84d3f9c332ed4158e1"


def artificial():
    q = t.board(PLAN)
    blocks = {}
    for i, n in enumerate((48, 64)):
        blocks[str(i)] = t.tobytes(
            {k: np.zeros((n, 16), np.float32) for k in t.policy.order(False)}, i
        )
    runs = []
    for j, i in enumerate((0, 1, 1, 0)):
        prefix = dict(sha256=t.stamp(i), plan=t.context(PLAN, q, i), seconds=1.0)
        runs.append(
            dict(
                order=t.policy.order(j > 1), prefix=prefix, seconds=2.0, raw=t.stamp(blocks[str(i)])
            )
        )
    return q, blocks, runs


def test_questions_without_outcomes(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Read grading data")

    monkeypatch.setattr(t, "targets", forbidden)
    monkeypatch.setattr(t, "TRUTH", None)
    q = t.board(PLAN)
    assert t.stamp(q["cases"]) == "c98d4ba4868a30d740ea75dd3489ca0865dd5ae2ee4b6563ead407cc6e72403f"
    assert (
        q["control"]["inputs"] == "79af8beade97170f344ac2d240681ac8ece45cb9f38e35a42b2d9e9760935a75"
    )
    assert [g["rows"] for g in q["groups"]] == [48, 64]
    assert len({tuple(x["inputs"]["estimate_udeg"]) for x in q["cases"]}) == 28
    _, old, _ = t.panel()
    assert len(old) == 4
    assert all(
        np.array_equal(x, y) for x, y in zip(t.workload(old), t.rules.readouts(old), strict=True)
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("nominal_pN_nm", 1071),
        ("nominal_pN_nm", True),
        ("mass_mDa", 121998150),
        ("estimate_udeg", [10_000] * 7),
        ("estimate_udeg", [float("nan")] * 8),
        ("targets", [1] * 8),
    ],
)
def test_reject_inputs(key, value):
    cases = t.panel()[0]
    cases[1]["inputs"][key] = value
    with pytest.raises(ValueError):
        t.workload(cases)


def test_exact_ratio_and_ties():
    assert t.scale(107, 1000) == 100
    assert round(t.scale(107, 1045)) == 104
    assert round(t.scale(107, 1055)) == 106


def test_neutral_and_replay(tmp_path, monkeypatch):
    q, blocks, runs = artificial()
    data = t.receipt(PLAN, q, blocks, runs)
    assert data["scores"] == 34048
    d = data["decisions"]
    assert len(d["bids"]) == 26
    assert d["probabilities"]["league"] == d["probabilities"]["soft-band"]
    assert np.all(np.asarray(d["inspector"]["league"]) == 0.125)
    assert np.all(np.asarray(d["probabilities"]["base"]) == 0.5)
    monkeypatch.setattr(t, "PICKS", tmp_path / "fake.json")
    t.write(t.PICKS, data, 1_000_000)
    assert t.recover(PLAN, t.digest(t.PICKS)) == (q["cases"], d)
    with pytest.raises(FileExistsError):
        t.write(t.PICKS, data, 1_000_000)
    data["decisions"]["bids"]["constant-0"]["spring"] = 1065
    t.PICKS.write_bytes(t.p.encode(data))
    with pytest.raises(ValueError, match="Changed forecasts"):
        t.recover(PLAN, t.digest(t.PICKS))


@pytest.mark.parametrize("field", ["raw", "order", "seconds", "plan", "sha256"])
def test_must_replay_both_passes(field):
    q, blocks, runs = artificial()
    if field == "plan":
        runs[3]["prefix"]["plan"]["part"] = 1
    elif field == "sha256":
        runs[3]["prefix"]["sha256"] = t.stamp(1)
    elif field == "order":
        runs[3]["order"].reverse()
    elif field == "seconds":
        runs[3][field] = 0
    else:
        runs[2]["raw"] = t.stamp(runs[0]["raw"])
    with pytest.raises(ValueError):
        t.receipt(PLAN, q, blocks, runs)


def test_bad_scores():
    _, blocks, _ = artificial()
    x = t.arrays(blocks["0"], 0)
    assert x["base"].shape == (48, 16)
    for v in [x["base"].astype("f8"), x["base"][:-1], np.full((48, 16), np.nan, np.float32)]:
        with pytest.raises(ValueError):
            t.tobytes(dict(x, base=v), 0)
    del blocks["1"]["base"]
    with pytest.raises(ValueError):
        t.arrays(blocks["1"], 1)


def test_physical_after_presentations():
    scores = np.zeros((112, 8))
    for i, shift in enumerate(t.p.SHIFTS):
        scores[i::4, :] = np.roll(np.arange(8) / 10, -shift)
    averaged, spread = t.aggregate(scores)
    np.testing.assert_array_equal(averaged, np.tile(np.arange(8) / 10, (28, 1)))
    assert spread == 0


def test_bids_can_skip_failures():
    v = np.zeros((28, 8))
    v[0] = v[-4] = v[5] = v[-3] = v[-2] = 0.5
    v[-3, -1] = 0.499999
    assert t.bid(v) == dict(loss=1065, original=1040, shared=1065, spring=0)
    with pytest.raises(ValueError):
        t.bid(v[:-1])
    v[-1, -1] = np.nan
    with pytest.raises(ValueError):
        t.bid(v)


def test_scoring_and_abstention():
    opts = dict(loss=[1000, 1065], original=[1040], shared=[], spring=[1000])
    bids = dict(loss=1000, original=1045, shared=0, spring=1000)
    r = t.score_bids(opts, bids)
    assert (r["mean_pN_nm"], r["best"], r["failed"], r["regret_pN_nm"], r["abstained"]) == (
        500,
        2,
        1,
        1105,
        1,
    )
    for bad in [True, 1045.0, 1070, -1]:
        with pytest.raises(ValueError):
            t.score_bids(opts, dict(bids, shared=bad))


def test_fictional_force_receipt(monkeypatch, tmp_path):
    monkeypatch.setattr(t, "TRUTH", tmp_path / "fiction.json")
    q, blocks, runs = artificial()
    source = t.plan()["sources"]
    doc = dict(
        version="tested-torque-1",
        protocol=t.trial.PIN,
        baseline_checks=24,
        attempts=320,
        runner=source["scripts/workshop/tested_torque.py"],
        code=source,
        directions={},
        ratings={a: {} for a in t.trial.ARMS},
    )
    for key, (a, n) in t.trial.jobs().items():
        signs = {}
        for j, label in enumerate(t.p.LABELS):
            ok = j != 2 or n in (1040, 1065) and a != "shared"
            signs[label] = dict(
                status="resolved", along_mdeg=40.0 if ok else 45.0, returns=True, passed=ok
            )
        doc["directions"][key] = signs
        doc["ratings"][a][str(n)] = t.trial.at_level(signs)
    t.write(t.TRUTH, doc, 1_000_000)
    signed, good = t.targets(t.digest(t.TRUTH), q["cases"])
    assert signed.shape == (28, 8) and np.sum(signed == 0) == 22
    assert good["shared"] == [] and good["original"] == [1040, 1065]
    result = t.grade(signed, good, t.receipt(PLAN, q, blocks, runs)["decisions"])
    assert result["oracle"]["best"] == 4 and result["oracle"]["mean_pN_nm"] == 798.75
    assert result["uniform_error"] == pytest.approx(result["challenged_error"]["league"])
    altered = deepcopy(doc)
    altered["directions"]["loss-1000"]["04+"]["passed"] = False
    t.TRUTH.write_bytes(t.p.encode(altered))
    with pytest.raises(ValueError):
        t.targets(t.digest(t.TRUTH), q["cases"])


@pytest.mark.skipif(not t.PICKS.is_file(), reason="Predictions pending")
def test_public_choices():
    rows, results = t.recover(PLAN, t.digest(t.PICKS))
    assert len(rows) == 28 and len(results["inspector"]) == 12
    if t.RESULT.is_file():
        assert (
            t.p.encode(t.result(PLAN, t.digest(t.PICKS), t.digest(t.TRUTH)))
            == t.RESULT.read_bytes()
        )
