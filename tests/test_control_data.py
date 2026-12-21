"""Exercise the portable motor environment with artificial rewards only."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.bevel import control_data as data


@pytest.fixture
def protocol(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_control

    return bevel_control


def game():
    rng = np.random.default_rng(98701)
    values = rng.uniform(0.5, 0.99, size=data.SHAPE)
    passed = rng.random(data.SHAPE) > 0.15
    return data.MotorGame(values * passed, passed)


def test_matrix_recovery(protocol):
    g = game()
    ctx = protocol.settings()
    assert g._menu == protocol.catalog(*ctx)[:-1]
    np.testing.assert_array_equal(g.cases, protocol.cases(*ctx)["train"])
    u = protocol.utility(g.credit)
    assert np.array_equal(g.utility, u)
    ref = protocol.train(ctx[0], u)
    p, q = g.self_play()
    np.testing.assert_allclose(p, ref["designer"], rtol=0, atol=1e-11)
    np.testing.assert_allclose(q, ref["tester"], rtol=0, atol=1e-11)
    assert g.bounds(p, q)["gap"] == pytest.approx(ref["curve"][-1]["gap"])
    assert g.pay(40, 2) == pytest.approx(u[40].mean() * 0.25 + 0.75 * (u[40, 0] + u[40, 3]) / 2)
    assert g.program(40)[0].input_tube == 1 / 16 and g.program(40)[1].limit == 2
    pos, m = g._menu[39]
    assert g.program(39, case=10) == (
        protocol.study.candidate(ctx[2], pos, g.cases[10].tolist()),
        m,
    )
    with pytest.raises(ValueError):
        g.program(81)
    with pytest.raises(ValueError, match="Pin"):
        data.MotorGame.open("unused", sha256=None)
    for a, b in (
        (g.credit, g.passed.astype(int)),
        (g.credit[:3], g.passed),
        (g.credit + 1, g.passed),
    ):
        with pytest.raises(ValueError):
            data.MotorGame(a, b)


def test_control_duel():
    env = pytest.importorskip("nanollm.bevel.duel", exc_type=ModuleNotFoundError)
    from pettingzoo.test import parallel_api_test, parallel_seed_test

    g = game()
    parallel_api_test(env.ControlDuel(g), num_cycles=12)
    parallel_seed_test(lambda: env.ControlDuel(g))
    for expected in [False, True]:
        player = env.ControlDuel(g, expected=expected)
        views, _ = player.reset(seed=417)
        assert views["designer"]["menu"].shape == (81, 4)
        assert views["tester"]["menu"].shape == (120, 2)
        assert np.array_equal(views["designer"]["menu"][40], [1.625, 1.125, 1.25, 5])
        for pair in ((81, 0), (0, 120), (40, False)):
            with pytest.raises(ValueError):
                player.step(dict(designer=pair[0], tester=pair[1]))
        _, rewards, _, _, info = player.step(dict(designer=40, tester=2))
        result = info["designer"]
        assert rewards["tester"] == -rewards["designer"] and result["pair"] == (0, 3)
        if expected:
            assert rewards["designer"] == g.pay(40, 2)
        else:
            k = result["case"]
            assert result["passed"] == tuple(g.passed[40, k])
            assert rewards["designer"] == g.utility[40, k]
            assert [result[name] for name in data.QUARTET] == list(g.credit[40, k])


def test_partial_download_excludes_validation(protocol, tmp_path):
    from bevel_package import Package, add

    ctx = protocol.settings()
    _, motor, base = ctx
    pilot = json.loads(Path("reports/bounded-bevel-examples.json").read_bytes())["rows"]
    good = next(x for x in pilot if not x["violations"])
    rows = []
    for i, t in protocol.agenda(ctx, "train", None):
        r = dict(
            good,
            index=i,
            stage=t.stage,
            case=t.case,
            trial=asdict(t.trial),
            design=asdict(t.design),
            controller=t.controller,
            motor=asdict(t.setting),
            endpoint=good["first_turn"],
        )
        if i == 30 and t.case == 4 and t.trial.cold and t.trial.load < 0:
            r.update(violations=["late_input"], credit=0.0, late_input=0.93)
        rows.append(r)
    pkg = Package(tmp_path / "data", link_large=False)
    menu = protocol.catalog(*ctx)
    add(pkg, "programs", "train", data.actions(base, menu[:-1]))
    add(pkg, "programs", "control", data.actions(base, menu[-1:], start=81))
    add(pkg, "installations", "train", data.conditions(protocol.cases(*ctx)["train"]))
    table = data.encode(rows, "train")
    assert data.decode(table, "train") == rows
    add(pkg, "launches", "train", table)
    add(pkg, "launches", "validation", table.slice(0, 1))
    card = tmp_path / "test.md"
    card.write_text("Fixture\n\n{{COUNTS}}")
    pkg.finish(card, "Training fixture", "launches", {})
    pin = digest(pkg.path / "manifest.json")
    db = Snapshot(pkg.path, sha256=pin)
    for file in db.files:
        if "/validation/" in file or "/control/" in file:
            (pkg.path / file).unlink()
    g = data.MotorGame.open(pkg.path, sha256=pin)
    assert g.passed.sum() == 5183 and g.passed[30, 4].tolist() == [True, True, True, False]
    assert g.credit[30, 4, -1] == 0
    with pytest.raises(ValueError):
        data.decode(table.slice(0, 1), "test")
    with pytest.raises(ValueError):
        data.MotorGame.open(pkg.path, sha256="0" * 64)
