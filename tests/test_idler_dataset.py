from dataclasses import asdict

import numpy as np
import pyarrow as pa
import pytest

from atompile import idler
from nanollm.transmission import dynamics as dyn
from nanollm.transmission import play


def test_blocked_comparisons():
    cfg = play.plan()
    p = cfg["test"]
    assert idler.counts(cfg) == dict(train=9216, validation=1216, test=576)
    cases = play.panel(p, "test")
    effect = np.full((4, 24), 0.25)
    observed = idler.bootstrap(effect, p, cases)
    assert observed["estimate"] == observed["low"] == observed["high"] == 0.25
    assert observed["wins"] == 96 and observed["losses"] == 0
    # Equal contributions by load even when every outcome in the group agrees.
    effect[:] = np.asarray([d.load for d in cases])[None, :]
    result = idler.bootstrap(effect, p, cases)
    assert result["low"] == result["high"] == np.mean(p["load"])


def test_qualification_accepts_unseated_and_rejects_changed_mount():
    cfg = play.plan()
    cfg["arms"] = ["uniform"]
    cfg["search"]["seeds"] = [4]
    cfg["selection"].update(shortlist=1, finalists=1)
    failure = dict(
        status="unseated",
        reason="center collision",
        steps=0,
        admissible=False,
        accurate=False,
        credit=0.0,
    )
    rows = []
    for key in ("qualify", "cycle"):
        duties = play.panel(cfg["selection"], key)
        batch = dict(
            definition=dict(
                programs=[dyn.CENTER], cases=[asdict(d) for d in duties], **cfg["selection"][key]
            ),
            rows=[[failure] * len(duties)],
        )
        rows.extend(idler.course_rows(batch, "validation", key, "uniform-4", "uniform", 4))
    table = pa.Table.from_pylist(rows, schema=idler.SCHEMA)
    idler.check(table, "validation", cfg, None, None)
    rows[1]["axial_angstrom"][1] += 0.03
    with pytest.raises(ValueError, match="Mismatched"):
        idler.check(pa.Table.from_pylist(rows, schema=idler.SCHEMA), "validation", cfg, None, None)


def test_full_match_order_and_recomputed_statistics():
    cfg = play.plan()
    p = cfg["test"]
    cfg["search"]["seeds"] = [9]
    p["resamples"] = 12
    labels = [a + "-9" for a in cfg["arms"]] + ["center", "manual", "model_greedy", "intact"]
    programs = {k: list(dyn.CENTER) for k in labels}
    receipt = dict(programs=programs, subset=labels)
    failure = dict(
        status="unseated",
        reason="center collision",
        steps=0,
        admissible=False,
        accurate=False,
        credit=0.0,
    )
    rows, summary = [], {}
    for stage in ("test", "refine", "endurance"):
        cases = play.panel(p, stage)
        summary[stage] = {}
        for label in labels:
            record = dict(
                definition=dict(
                    programs=[dyn.CENTER],
                    cases=[asdict(d) for d in cases],
                    **p["cycle" if stage == "test" else stage],
                ),
                rows=[[failure] * len(cases)],
            )
            rows.extend(idler.course_rows(record, "test", stage, label))
            summary[stage][label] = record["rows"][0]
    report = {"results": idler.score(cfg, summary)}
    table = pa.Table.from_pylist(rows, schema=idler.SCHEMA)
    idler.check(table, "test", cfg, receipt, report)
    with pytest.raises(ValueError, match="order"):
        idler.check(table.take([1, 0, *range(2, len(table))]), "test", cfg, receipt, report)
    report["results"]["arms"]["model"]["passed"] = 1
    with pytest.raises(ValueError, match="Different held-out"):
        idler.check(table, "test", cfg, receipt, report)


def test_replay_tracks_opponents_on_identical_moves():
    from atompile import idler_replay

    cfg = play.plan()
    p = cfg["search"]
    p.update(rounds=2, duels=2)
    cfg["selection"].update(shortlist=1, finalists=1)
    seed, arm = 11, "model_play"
    options = tuple((i,) for i in dyn.CENTER)
    prior = [np.zeros(1) for _ in options]
    rng = np.random.default_rng(seed)
    player = play.Player(options, prior, p)
    label = f"{arm}-{seed}"
    failure = dict(status="unseated", admissible=False, credit=0.0)

    def rows(moves, cases, stage, round_info=None):
        data = dict(
            definition=dict(
                programs=[list(m) for m in moves],
                cases=[asdict(c) for c in cases],
                pitches=2,
                dt=0.01,
            ),
            rows=[[failure] * len(cases)] * len(moves),
        )
        return list(
            idler.course_rows(
                data, "train" if round_info else "validation", stage, label, arm, seed, round_info
            )
        )

    training = []
    validation = []
    for epoch in range(2):
        cases = play.train_panel(p, rng)
        moves, opponents = player.sample(rng)
        training += rows(
            moves, cases, "game", dict(epoch=epoch, opponents=opponents, payoffs=[0.0, 0.0])
        )
    for name in ("qualify", "cycle"):
        validation += rows([dyn.CENTER], play.panel(cfg["selection"], name), name)

    validation = pa.Table.from_pylist(validation, schema=idler.SCHEMA).to_pylist()

    def replay():
        return idler_replay.restore(
            cfg, arm, seed, prior, options, iter(training), iter(validation)
        )

    assert replay()["program"] == list(dyn.CENTER)
    training[0]["payoff"] = 2e-8
    with pytest.raises(ValueError, match="opponent"):
        replay()
    training[0]["payoff"] = 0.0
    training[-1]["opponent_epoch"] = 1 - training[-1]["opponent_epoch"]
    with pytest.raises(ValueError, match="opponent"):
        replay()
    training[0]["axial_angstrom"][0] += 0.02
    with pytest.raises(ValueError, match="condition"):
        replay()
    training[0]["program"] = [0] * 9
    with pytest.raises(ValueError, match="order"):
        replay()
