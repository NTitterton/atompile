"""Make two-step gains conditional on the same starts and the original answers."""

from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import fine_cuts as runner

f = runner.f
d = f.d


def result(mask, uniform=1):
    v = np.tile(np.array([4, 4, uniform], np.int64), (mask.bit_count(), 1))
    return f.score.Result((mask,) * 5, v, "a" * 64)


def questions():
    cfg = f.settings()
    return d.read(d.PLAN, cfg["sources"][str(d.PLAN)])["drafts"]["test"]


def test_pinned_sources_and_assignment_order():
    drafts = questions()
    rr = dict(zip(f.PLAYERS, (["22"] * 480, ["12"] * 480, ["22"] * 480, ["11"] * 480), strict=True))
    plan = f.schedule(drafts, rr)
    assert len(plan["measure"]) == 1441
    assert plan["measure"][:4] == [d.REFERENCE] + [
        d.complete(drafts[0], v) for v in ("22", "12", "11")
    ]
    assert plan["drawings"][-1]["index"] == 479
    with pytest.raises(ValueError):
        f.schedule(drafts[:-1], rr)
    with pytest.raises(ValueError):
        f.schedule(drafts, rr | {"supervised": ["03"] * 479})
    with pytest.raises(ValueError):
        f.schedule(drafts, rr | {"local": ["14"] * 480})
    del rr["fixed"]
    with pytest.raises(ValueError):
        f.schedule(drafts, rr)


def test_shared_gate_and_score():
    a, b, c = result(3, 1), result(9, 2), result(10, 3)
    outcomes = f.outcomes(a, b, c)
    assert outcomes == {
        "20fs": (500000, 3),
        "5fs": (1000000, 9),
        "1.25fs": (1500000, 10),
        "joint": (1250000, 8),
    }
    assert f.movements([3], [8]) == dict(shared=0, lost=2, gained=1, neither=125)
    assert f.outcomes(b, a, result(8, 3))["joint"] == (0, 0)
    with pytest.raises(ValueError):
        f.movements([1], [])


def test_change_of_winner_and_identical_actions():
    a, b, c = result(3, 1), result(9, 2), result(10, 3)
    x = f.outcomes(a, b, c)
    y = f.outcomes(result(1, 1), c, c)
    data = {"x": x, "y": y}
    players = dict(
        league=["x", "x", "y"],
        supervised=["y", "x", "x"],
        fixed=["x", "x", "y"],
        local=["y", "y", "y"],
    )
    scores, deltas = f.compare(players, data)
    assert deltas["supervised"]["20fs"].tolist() == [250000, 0, -250000]
    assert deltas["supervised"]["joint"].tolist() == [-1750000, 0, 1750000]
    m = scores["joint"]["against"]["supervised"]
    assert (m["win"], m["tie"], m["loss"]) == (1, 1, 1)
    assert m["transition"]["counts"] == [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    assert m["transition"]["identical"] == 1 and m["transition"]["different_tie"] == 0
    assert scores["joint"]["against"]["fixed"]["transition"]["identical"] == 3
    data["y"] = x
    m = f.compare(players, data)[0]["joint"]["against"]["supervised"]
    assert m["transition"]["different_tie"] == 2
    with pytest.raises(ValueError):
        f.order(np.array([0]), np.array([1]), np.array([True]))


def test_resampled_change_matches_separate_brake_calculation():
    drafts = questions()
    v = np.arange(-240, 240, dtype=np.int64) * 100
    differences = dict.fromkeys(f.METHODS, v)
    r = f.sensitivity(drafts, differences)
    assert r["20fs"] == f.original.resample(drafts, v)
    assert r["5fs"] == r["1.25fs"] == r["20fs"]
    assert r["joint"]["range"] == [x / 2 for x in r["20fs"]["range"]]
    assert r["change"]["scaled"] == [-x for x in reversed(r["joint"]["scaled"])]
    differences["joint"] = 2 * v
    other = f.sensitivity(drafts, differences)
    assert other["change"]["range"] == [0, 0]
    assert other["joint"]["range"] == r["20fs"]["range"]
    for m in f.METHODS:
        differences[m] = np.full(480, f.SCALE[m], np.int64)
    assert f.sensitivity(drafts, differences)["joint"]["range"] == [1, 1]
    differences["joint"][0] += 1
    with pytest.raises(ValueError):
        f.sensitivity(drafts, differences)


def test_synthetic_study_uses_every_drawing_and_start():
    drafts = questions()
    plan = f.schedule(drafts, {k: ["01"] * 480 for k in f.PLAYERS})
    raw = dict.fromkeys(plan["measure"], {p: result(3).pack() for p in f.transfer.PANELS})
    coarse = dict.fromkeys(plan["measure"][1:], result(12, 3))
    x = f.summarize(plan, coarse, raw)
    assert x["questions"] == x["unique"] == 480 and x["launches"] == 481 * 1280
    assert x["primary"] == x["original"] == x["change"] == 0
    assert x["sensitivity"]["change"]["zero"] == 20000
    assert x["scores"]["joint"]["players"]["league"]["from_screen"]["lost"] == 960
    assert x["scores"]["joint"]["players"]["fixed"]["mean"] == 0.5 / 128
    d.encode(x)
    raw.pop(d.REFERENCE)
    with pytest.raises(ValueError):
        f.summarize(plan, coarse, raw)


def test_restart_and_reverse_controls(tmp_path):
    root = tmp_path / "trial"
    word = "13" * 8
    rows = {k: result(4).pack() for k in f.transfer.PANELS}
    wrong = {k: result(3).pack() for k in f.transfer.PANELS}
    for phase in runner.PHASES:
        (root / phase).mkdir(parents=True)
    with pytest.raises(ValueError, match="Missing"):
        runner.pair(root, "repeat", word, {}, lambda _: rows)
    runner.pair(root, "measure", word, {}, lambda _: rows)
    runner.pair(root, "measure", word, {}, lambda _: pytest.fail("Recomputed a saved record"))
    with pytest.raises(ValueError, match="Different fine"):
        runner.pair(root, "repeat", word, {}, lambda _: wrong)
    runner.pair(root, "repeat", word, {}, lambda _: rows)
    assert runner.collect(root, [word], {}) == {word: rows}
    with pytest.raises(ValueError, match="Different"):
        runner.collect(root, [word], {"study": 1})
    (root / "measure" / "extra").touch()
    with pytest.raises(ValueError, match="Extra"):
        runner.collect(root, [word], {})


def test_previous_six_wheels_independently():
    cfg = f.settings()
    ref = d.read(d.CONTROL, cfg["sources"][str(d.CONTROL)])
    archive = d.read(d.archive(d.CONTROL), ref["archive"], packed=True)
    assert len(archive) == 6
    for word, raw in archive.items():
        steps = {k: f.score.receiver(runner.runner.f.unpack(raw[k])) for k in f.METHODS[:-1]}
        live = f.outcomes(*(steps[k] for k in f.METHODS[:-1]))
        runner.runner.control(word, {k: steps[k].pack() for k in f.transfer.PANELS})
        strong, weak = (steps[k] for k in f.transfer.PANELS)
        for row in strong, weak:
            assert len(row.rewards()) == 128
        same = [i for i in range(128) if all(s.robust >> i & 1 for s in (strong, weak))]
        value = sum(int(r.rewards()[i]) for r in (strong, weak) for i in same)
        assert live["joint"] == (value, sum(1 << i for i in same))


def test_real_answer_and_score_binding():
    if not f.CHOICES.exists():
        pytest.skip("Awaiting four fixed answer lists")
    plan = f.locked(f.digest(f.CHOICES))
    assert 481 <= len(plan["measure"]) <= 1921
    if not f.RESULT.exists():
        pytest.skip("Awaiting measured scores")
    report = d.read(f.RESULT, f.digest(f.RESULT))
    assert report["choices"] == f.digest(f.CHOICES) and report["protocol"] == f.PIN
    assert report["repeats"] == report["launches"] == len(plan["measure"]) * 1280
    p = Path("reports/brake-results.json")
    if p.exists():
        first = d.read(p, f.digest(p))
        assert first["test"] == report["test"] and first["votes"] == plan["ballot"]
        assert first["primary"]["mean"] == report["original"]
        assert first["sensitivity"] == report["sensitivity"]["20fs"]
        assert first["panels"]["test"]["gain"] == report["gaps"]["20fs"]
        for k in f.PLAYERS:
            for m in ("robust", "starts", "credit", "mean"):
                assert (
                    first["panels"]["test"]["actors"][k][m]
                    == report["scores"]["20fs"]["players"][k][m]
                )


def test_complete_worker_recovery_and_cpu_archive(tmp_path, monkeypatch):
    # Two legal sources. One is the already measured repeating rim. No ballot
    # or evaluation labels are needed to exercise the file protocol.
    cfg = f.settings()
    d0 = d.read(d.CONTROL, cfg["sources"][str(d.CONTROL)])
    prior = d.read(d.archive(d.CONTROL), d0["archive"], packed=True)
    words = [d.REFERENCE, *sorted(set(prior) - {d.REFERENCE})]
    setup = {
        w: {
            k: f.score.receiver(runner.runner.f.unpack(prior[w][k])).pack()
            for k in f.transfer.PANELS
        }
        for w in words
    }
    events = []

    def simulate(word, table, params, reverse):
        assert params == word
        events.append((word, reverse))
        return setup[word]

    plan = {"measure": words}
    monkeypatch.setattr(f, "locked", lambda pin, deep=False: plan)
    monkeypatch.setattr(runner.runner, "evaluate", simulate)
    monkeypatch.setattr(runner, "source", lambda pin: {"choices": pin})
    monkeypatch.setattr(runner.runner.f, "fields", lambda name: None)
    monkeypatch.setattr(runner.search.x, "reduce_fields", lambda table, x, y: None)
    monkeypatch.setattr(runner.search.x, "params", lambda word, rebuild: word)
    monkeypatch.setattr(runner.search.m.f, "budget", lambda *_: None)
    monkeypatch.setattr(f, "RESULT", tmp_path / "summary.json")
    monkeypatch.setattr(f, "TAPE", tmp_path / "payload.json.gz")

    def grade(chosen, test, data):
        assert chosen == plan and data == setup
        return {
            "launches": 1280 * len(data),
            "primary": 0.0,
            "change": 0.0,
            "unique": len(words) - 1,
        }

    monkeypatch.setattr(f, "evaluate", grade)
    root = tmp_path / "fresh"
    for mode in runner.PHASES:
        for _ in range(2):
            runner.run(mode, "e" * 64, root, tmp_path / "fields", 1, 0)
    assert events == [(w, False) for w in words] + [(w, True) for w in reversed(words)]

    def archive(mode, seal=None):
        runner.archive(mode, "e" * 64, "f" * 64, root, 0, seal)

    archive("record")
    pin = f.digest(f.RESULT)
    archive("verify")
    archive("check", pin)
    with pytest.raises(ValueError, match="fresh pair"):
        archive("record")
    with pytest.raises(ValueError):
        archive("check", "d" * 64)
    assert pin == f.digest(f.RESULT)
