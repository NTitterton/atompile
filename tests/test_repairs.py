"""The local model may supply six numbers. Observation and simulator boundaries stay fixed."""

import copy
import gzip
import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pytest

from nanollm.rival import game as g
from nanollm.rival import league
from nanollm.rival import program as p
from nanollm.rival import repair as r
from nanollm.rival import repair_results as a

GOOD = "005000059000003000"


def test_masks_and_continuous_offsets():
    move = p.Edit.parse(GOOD)
    assert move.values == (5, 0, 59, 0, 3, 0)
    assert p.Edit.from_tokens(5, move.indices()) == move
    parent = g.openings()[0]
    assert move.apply(parent).program == [0, 59, 82.35, -0.75, 0]
    assert move.apply(parent, noise=(-1, 2)).program == [0, 59, 82.295, -0.5, 0]
    edge = p.Edit(8, 60, 60, 10, 12, 15)
    assert edge.apply(g.Build(0, 59, 83, 0, 1)).program == [60, 60, 83.6, 6.9, 0]
    for raw in (
        "9" + GOOD[1:],
        GOOD[:-1],
        GOOD + "\n",
        "\n" + GOOD,
        GOOD + "()",
        GOOD.replace("059", "012"),
        GOOD.replace("003", "013"),
        "０" * 18,
        {},
        None,
    ):
        with pytest.raises(ValueError):
            p.Edit.parse(raw)
    with pytest.raises(ValueError):
        p.Edit(False, 0, 0, 0, 0, 0)


def test_first_failure_and_tie():
    rows = [dict(failed=failed) for failed in [[], ["ratio", "phase"], ["support", "ratio"], []]]
    assert p.diagnosis(rows) == 6
    rows[0]["failed"] = ["ratio"]
    assert p.diagnosis(rows) == 7
    assert p.diagnosis([dict(failed=[])] * 4) == 0
    with pytest.raises(ValueError):
        p.diagnosis([dict(failed=["unknown"])] * 4)


def test_same_duty_and_counterbalancing():
    assert r.size() == 192
    pairs = [r.assignment(i) for i in range(r.size())]
    assert len({v for _, s, t in pairs for v in (s, t)}) == 384
    assert not {s for _, _, s in pairs}.intersection(g.panel("test"))
    for i, (b, s, t) in enumerate(pairs):
        assert s.pitch == t.pitch and s.load == t.load and s.diameter != t.diameter
        assert b == g.openings()[i % 6]
        assert set(r.order(i)) == set(r.plan()["arms"])
    for i in range(6):
        assert sum(r.order(k)[0] == "readings" for k in range(i, r.size(), 6)) == 16
    indices = a.samples()
    diff = a.delta(np.arange(192) % 6, np.zeros(192), indices)
    assert diff["difference"] == 2.5 and diff["interval"] == [2.5, 2.5]


def test_visibility_and_atom_pair():
    b, s, _ = r.assignment(0)
    trial = dict(dt=0.03, pitches=1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        rows = g.matches(pool, [b], [s], trial)[0]
    blind = r.query("blind", 0, 0, b, s, None)
    assert blind == r.query("blind", 0, 0, b, s, [{"private": 123}])
    view = r.query("readings", 0, 0, b, s, rows)
    assert "cold+" in view["prompt"] and "cold+" not in blind["prompt"]
    assert "Closest cold-start" not in blind["prompt"]
    assert blind["seed"] == view["seed"]
    q = p.contact(b, s, rows)
    if q:
        assert np.linalg.norm(q["delta_angstrom"]) == pytest.approx(q["distance_angstrom"])
        assert q["driver_z"] in (1, 6) and q["follower_z"] in (1, 6)
    with pytest.raises(ValueError):
        r.query("readings", 0, 1, b, s, rows[:3])


def test_idle_and_limited_answer(tmp_path):
    def counters(n):
        return f'vllm:num_requests_running{{engine="0"}} 0\nvllm:num_requests_waiting{{engine="0"}} {n}\n'

    assert r.idle(counters(0)) and not r.idle(counters(1))
    with pytest.raises(ValueError):
        r.idle("")
    record = dict(prompt_tokens=3, completion_tokens=6, vocabulary="a" * 64, code=GOOD)
    with pytest.raises(ValueError):
        r.validate(dict(record, text="unexpected"))
    with pytest.raises(ValueError):
        r.validate(dict(record, code=GOOD + ";"))
    path = tmp_path / "answer.json.gz"
    assert r.answer(path, {"seed": 123}, lambda q: record) == record
    assert r.answer(path, {"seed": 123}, None) == record
    with pytest.raises(ValueError):
        r.answer(path, {"seed": 124}, None)


def test_causal_grammar_in_one_token_calls():
    model = r.plan()["model"]
    seen = []

    def endpoint(request):
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": model["name"]}]})
        if path == "/metrics":
            return httpx.Response(
                200,
                text='vllm:num_requests_running{engine="0"} 0\nvllm:num_requests_waiting{engine="0"} 0\n',
            )
        obj = json.loads(request.content)
        if path == "/tokenize":
            if not obj["add_special_tokens"]:
                return httpx.Response(200, json={"tokens": list(range(61))})
            return httpx.Response(200, json={"tokens": [500] + seen})
        i = len(seen)
        assert (
            path == "/v1/completions" and obj["prompt"] == [500] + seen and obj["max_tokens"] == 1
        )
        assert obj["allowed_token_ids"] == list(p.domains()[i])
        value = int(GOOD[3 * i : 3 * i + 3])
        seen.append(value)
        return httpx.Response(
            200,
            json=dict(
                model=model["name"],
                usage=dict(prompt_tokens=i + 1, completion_tokens=1),
                choices=[dict(text=f"{value:03}", token_ids=[value], finish_reason="length")],
            ),
        )

    with httpx.Client(
        base_url="http://unit.test", transport=httpx.MockTransport(endpoint)
    ) as client:
        with pytest.raises(ValueError):
            r.Responder(client, "another model")
        run = r.Responder(client, model["revision"])
        b, s, _ = r.assignment(0)
        result = run(r.query("blind", 0, 0, b, s, None))
        assert r.validate(result) == GOOD
        assert seen == list(p.Edit.parse(GOOD).values)


def test_two_repairs_select_and_check_independent_stress(monkeypatch, tmp_path):
    cfg = copy.deepcopy(r.plan())
    cfg["select"].update(dt=0.04, pitches=1)
    cfg["test"].update(dt=0.04, pitches=1)
    cfg["analysis"]["resamples"] = 8
    monkeypatch.setattr(r, "plan", lambda: cfg)
    monkeypatch.setattr(r, "size", lambda: 1)
    monkeypatch.setattr(a, "samples", lambda: np.zeros((8, 1), dtype=int))
    model_calls = []

    def model(prompt):
        model_calls.append(prompt)
        return dict(prompt_tokens=21, completion_tokens=6, code=GOOD, vocabulary="a" * 64)

    path = tmp_path / "selection.json"
    report = tmp_path / "result.json"
    with ThreadPoolExecutor(max_workers=1) as pool:
        played = r.session(tmp_path, 0, pool, model)
    assert len(model_calls) == 4 and played == r.session(tmp_path, 0)
    arm = played["arms"]["readings"]
    assert arm["turns"][1]["build"][3] == -1.5
    assert arm["turns"][0]["build"][3] == -0.75
    seal = a.seal(tmp_path, path, verify=False)
    assert seal == a.seal(tmp_path, path, verify=True)
    with pytest.raises(ValueError):
        a.locked(path, "0" * 64)
    a.test(tmp_path, path, seal, [0], 1, verify=False, reserve=1)
    rated = a.measure(tmp_path, path, seal, report, verify=False)
    assert rated["difference"] == 0
    assert rated == a.measure(tmp_path, path, seal, report, verify=True)
    locked = a.locked(path, seal)
    entry = locked["builds"][0]
    entry["opening"][2] += 0.05
    with pytest.raises(ValueError):
        a.panel(tmp_path, seal, 0, "transfer", entry)
    bad = tmp_path / "fit/session-000/readings-1.answer.json.gz"
    mutable = json.loads(gzip.decompress(bad.read_bytes()))
    mutable["data"]["answer"]["code"] = "0" * 18
    bad.write_bytes(gzip.compress(json.dumps(mutable).encode()))
    with pytest.raises(ValueError):
        league.restore(bad)
