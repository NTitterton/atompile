"""Check paired signs, response validation and reuse of the event scoring code."""

import itertools
import json
import math
from pathlib import Path

import pytest

from atompile import direct_grades as g
from atompile.fetch import digest
from examples.benchmark import events
from examples.benchmark import grade_direct as app


def test_exact_signs():
    for n in range(11):
        flips = list(itertools.product((False, True), repeat=n))
        for i in range(n + 1):
            probability = sum(abs(sum(x) * 2 - n) >= abs(2 * i - n) for x in flips) / len(flips)
            assert g.binomial(i, n - i) == probability
    assert g.binomial(1024, 1024) == 1
    assert math.isclose(g.binomial(0, 30), 2**-29)
    for a, b in [(0, 2049), (-1, 4), (False, 3), (1, 1.0)]:
        with pytest.raises(ValueError):
            g.binomial(a, b)


def test_strict():
    panel = [(0b101, [0b101, 0b111, 0b010, 0b001] + [0] * 44)] * 5
    a = [0, 1, 2, 3, None]
    b = [1, 2, 1, 3, 1]
    assert g.wins(panel, a) == [False, True, False, False, False]
    assert g.paired(panel, a, b) == dict(
        drafts=5, common=0, neither=1, moved=4, gained=3, lost=1, net=2, two_sided=0.625
    )
    assert g.frequency(a) == dict(choices=4, mode=0, uses=1)
    assert g.frequency(b) == dict(choices=3, mode=1, uses=3)
    with pytest.raises(ValueError):
        g.wins(panel, [0])
    with pytest.raises(ValueError):
        g.wins(panel, [False] * 5)


def test_compare_roles():
    lib = events.module("inspect-design")
    m = events.EVENTS["inspect-design"]
    rows = [{"id": lib["ident"]("designer", i)} for i in range(8)]
    worlds = [(str(i), 1, 0) for i in range(8)]
    answer = [[1, 3, 0] + [1] * 45 for _ in rows]
    panel = list(zip([1] * len(rows), answer, strict=True))

    def score(raw):
        return lib["score"]("designer", worlds, answer, raw)

    def cast(answers):
        return g.d.e.transfer.lines(dict(row, move=k) for row, k in zip(rows, answers, strict=True))

    base = cast([0, 1] * 4)
    policy = cast([1] * 8)
    report = g.evaluate(m, rows, panel, score, {"gpt-oss/base": base, "gpt-oss/league": policy})
    pair = report["paired"]["gpt-oss/base"]["gpt-oss/league"]
    assert pair["gained"] == 4 and pair["lost"] == 0 and pair["two_sided"] == 0.125
    with pytest.raises(ValueError):
        g.evaluate(m, rows, panel, score, {"bad": base + policy})
    with pytest.raises(ValueError):
        g.evaluate(m, rows, panel, score, {"bad": b""})


def test_public_samples():
    event, lib, rows, _ = events.packet("preserve")
    fn, panel = g.theme(vars(events), event, lib, rows)
    payload = g.d.e.transfer.lines(dict(id=q["id"], move=i % 48) for i, q in enumerate(rows))
    record = g.evaluate(event, rows, panel, fn, {"gpt-oss/base": payload})
    assert record["players"]["gpt-oss/base"]["grade"] == events.score(event, lib, payload)
    assert not record["paired"]["gpt-oss/base"]


def test_cli_options():
    with pytest.raises(SystemExit):
        app.main(["answers", "unregistered"])
    with pytest.raises(SystemExit):
        app.main(["verify", "--gpt-oss", "b" * 64])


@pytest.mark.parametrize("k", g.d.e.EVENTS)
def test_original_grader(k):
    spec = g.d.e.definition(k)
    e, lib, rows, _ = events.packet(spec.event)
    if not events.ready(e, lib):
        with pytest.raises(ValueError):
            g.theme(vars(events), e, lib, rows)
        return
    score, panel = g.theme(vars(events), e, lib, rows)
    response = {
        "move": 1,
        "probabilities": [0.4] * 8,
        "weights": [0.125] * 8,
        "axes": [0, 1, 2, 3],
        "choice": "B",
        "torque_pN_nm": 1000,
    }

    def answer(q):
        x = (
            response[e.field]
            if e.field != "checks"
            else [int(g.d.starts(q["prompt"]).argmax())] * 48
        )
        return dict(id=q["id"], **{e.field: x})

    raw = g.d.e.transfer.lines(answer(q) for q in rows)
    result = g.evaluate(e, rows, panel, score, {"control": raw})
    assert result["players"]["control"]["grade"] == events.score(e, lib, raw)


def test_final_result():
    if not g.SCORE.exists():
        pytest.skip("Await both public nine-task submissions")
    ref = json.loads(g.SCORE.read_bytes())
    assert {k: digest(g.archive.names(k)[0]) for k in g.d.MODELS} == ref["predictions"] == app.PINS
    assert ref["method"] == digest(Path(g.__file__))
    assert ref["primary"]["drafts"] == 2048
    assert len(ref["events"]) == 9
    for item in ref["events"].values():
        assert len(item["players"]) == 14
