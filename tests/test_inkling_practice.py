"""Supplementary comparisons preserve all prompts, predictions, and physical identities."""

from copy import deepcopy

import pytest
from test_practice_replay import trial

from atompile import inkling_practice as s

a = s.packet


def sample():
    cfg = s.settings()
    questions = a.questions()
    rows = s.entries(
        questions,
        [
            [0.0] * 6 if x["event"] == "forecast" else [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
            for x in questions
        ],
    )
    return {
        "pass": "record",
        "plan": s.PIN,
        "checkpoint": cfg["revision"],
        "packet": cfg["questions"],
        "tokens": cfg["encoding"],
        "logits": len(questions) * 6,
        "records": rows,
        "code": {"stub": "demo"},
        "runtime": {},
        "history": s.seal(questions, rows),
    }


def test_seal(tmp_path):
    doc = sample()
    p = tmp_path / "one.json"
    p.write_bytes(a.encode(doc))
    assert s.read(p, a.sha(p.read_bytes())) == doc
    with pytest.raises(ValueError):
        s.read(p, "0" * 64)
    assert [len(s.lines(doc, k)) for k in s.scorer.ORDERS] == [384, 288]
    rows = a.questions()
    items = [trial(q, i) for i, q in enumerate(rows[:384])]
    answers, text = s.results(items, doc)
    assert len(text[1].splitlines()) == 288
    score = s.comparison.collect(items, [answers])
    assert score["consistency"]["repair"]["same_action"] == 0
    assert score["original"]["forecast"]["accuracy"] == pytest.approx(1 / 6)
    rule = s.comparison.rule(items)
    assert s.comparison.collect(items, [rule])["consistency"]["repair"]["same_action"] == 48
    assert s.comparison.changes(items, [rule], [answers])["original"]["repair"]["n"] == 48


def test_replay():
    original = sample()
    repeat = deepcopy(original)
    repeat["pass"] = "replay"
    audit = s.compare(original, repeat)
    assert audit["matched_logits"] == 4032
    repeat["records"][0]["logits"][0] += 0.5
    repeat["history"] = s.seal(a.questions(), repeat["records"])
    out = s.compare(original, repeat)
    assert not out["identical"] and out["matched_logits"] == 4031 and out["different_answers"] == 0
    with pytest.raises(ValueError):
        s.compare(original, original)
    repeat["code"] = {}
    with pytest.raises(ValueError):
        s.compare(original, repeat)


@pytest.mark.parametrize("change", ["score", "choice", "probability", "order", "missing"])
def test_untrusted_answers(change):
    doc = sample()
    q = a.questions()
    rows = doc["records"]
    if change == "score":
        rows[0]["logits"][0] = 2.0
    if change == "choice":
        rows[0]["answer"] = "E"
    if change == "probability":
        next(r for r in rows if "probability" in r)["probability"] = 0
    if change == "order":
        rows.reverse()
    if change == "missing":
        rows.pop()
    with pytest.raises(ValueError):
        s.seal(q, rows)
