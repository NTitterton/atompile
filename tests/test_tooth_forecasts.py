"""Independent submissions, integrity guards, and paired scoring for the forecast panel."""

from itertools import product

import pytest

from atompile import tooth_forecasts as f
from atompile import tooth_grades as g
from atompile.fetch import digest


def sample():
    masks = [f"{v:08b}XYZ00000" for v in range(16)]
    doc = dict(templates=masks, words=[g.experiment.variants(q) for q in masks])
    data = {}
    for group in doc["words"]:
        for w in group:
            data[w] = [
                dict(key=[i, 0, s], ok=g.experiment.predict(w[8:11], i))
                for i, s in product((2, 3, 4), f.STEPS)
            ]
    return doc, data


def test_arrangement_and_truth():
    doc, rows = sample()
    oracle = f.assigned("neighbor", "rule", {})
    natural = f.questions(doc, g.examples())
    assert len(natural) == 96 and natural[1]["cuts"][-1] == "313"
    assert "rule" not in natural[0] and "rule" in f.questions(doc, g.examples(), "rule")[0]
    assert not any("answer" in item for item in natural)
    assert f.decisions(doc, rows) == (oracle, 0)
    assert f.decode(f.encode(oracle)) == oracle
    vals = f.score(oracle, oracle)
    assert vals["held"]["correct"] == 1152 and vals["shown"]["correct"] == 384
    assert vals["all"]["correct"] == 1536 and vals["all"]["passes"] == 848
    assert [z["passes"] for z in vals["all"]["by_brake"]] == [320, 272, 256]
    split = doc["words"][0][f.CODES.index("002")]
    rows[split][0]["ok"] = False
    y, n = f.decisions(doc, rows)
    assert n == 1 and f.score(y, oracle)["held"]["false_pass"] == 1
    rows[split].pop()
    with pytest.raises(ValueError):
        f.decisions(doc, rows)


def test_order_and_duplicate_ids():
    prediction = "001111001001" * 128
    raw = f.encode(prediction)
    assert f.decode(raw) == prediction
    lines = raw.splitlines()
    assert f.decode(b"\n".join(reversed(lines))) == prediction
    for altered in (
        lines[:-1],
        lines[1:] + lines[1:2],
        [b'{"id": "a", "answer": "1"}'] + lines[1:],
        [b"[]"] + lines[1:],
    ):
        with pytest.raises(ValueError):
            f.decode(b"\n".join(altered))
    with pytest.raises(ValueError):
        f.encode("1" * 1535 + "x")


def test_paired_difference():
    plan, data = sample()
    good = f.assigned("neighbor", "rule", {})
    answers = {
        "panels": {
            k: {
                m: {"answers": good if k == "league" or m == "rule" else "0" * 1536}
                for m in f.MODES
            }
            for k in f.PLAYERS[:4]
        }
    }
    result = f.evaluate(plan, data, answers)
    eligible = result["players"]["examples"]["league"]["held"]
    assert result["primary"]["net"] == eligible["passes"] == sum(result["primary"]["by_background"])
    assert result["primary"]["loss"] == 0 and result["pairs"]["rule"]["base"]["same"] == 1152
    assert result["hint"]["base"] == result["primary"]


def test_released_score():
    if not g.RESULT.exists():
        pytest.skip("Awaiting locked answers and trajectories")
    doc = g.d.read(g.RESULT, digest(g.RESULT))
    t = g.experiment
    plan = g.d.read(t.PLAN, doc["plan"])
    report = g.d.read(t.OUT, doc["result"])
    data = g.d.read(t.RAW, report["archive"], 22_000_000, packed=True)
    choices = g.locked(doc["forecasts"])
    assert all(doc[k] == v for k, v in f.evaluate(plan, data, choices).items())
