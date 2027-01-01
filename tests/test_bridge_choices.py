"""Exercise the bridge archive, including physically separate model traversals."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import bridge_choices as game
from atompile.fetch import digest

p = game.p


def sample():
    rng = np.random.default_rng(202888)
    values = {
        name: rng.standard_normal((p.CONTEXTS, p.WIDTH), dtype=np.float32)
        for name in game.order(False)
    }
    raw = {}
    offset = 0
    for i, n in enumerate(game.SIZES):
        raw[str(i)] = game.pack({k: v[offset : offset + n] for k, v in values.items()}, n)
        offset += n
    return values, raw


def receipt(values):
    paired = game.paired(values)
    checks = {str(i): {} for i in p.SEEDS}
    for i in p.SEEDS:
        for stage in p.STAGES:
            v = paired[f"{stage}-{i}"]
            checks[str(i)][stage] = {"result": p.pack(v, "<f4")}
    return {"base": p.pack(paired["base"], "<f4"), "checks": checks}


def test_canonical():
    assert game.SIZES == (384, 384, 384, 384, 160)
    assert game.order(False) == game.order(True)[::-1]
    assert game.SCORES == 193344
    values, raw = sample()
    assert len(p.tb.encode(raw)) < game.LIMIT
    tables = game.unpack(raw)
    for k, v in values.items():
        np.testing.assert_array_equal(v, tables[k])
    group = game.check_training(receipt(values), tables)
    assert len(group) == 10
    a, b = group["supervised-828033"], group["league-828032"]
    assert np.array_equal(a[:, :2], values["design-supervised-828033"][:, :2])
    assert np.array_equal(b[:, 2:], values["challenge-league-828032"][:, 2:])
    tables["challenge-fixed-828031"][-1, 2] += 1
    with pytest.raises(ValueError, match="training"):
        game.check_training(receipt(values), tables)
    raw["0"]["base"] += " "
    with pytest.raises(ValueError):
        game.unpack(raw)


@pytest.mark.parametrize("corruption", ["missing", "empty", "width", "type", "nan"])
def test_invalid_parts(corruption):
    tables = {k: np.zeros((16, 6), np.float32) for k in game.order(True)}
    if corruption == "missing":
        del tables["base"]
    elif corruption == "empty":
        tables["base"] = tables["base"][:0]
    elif corruption == "width":
        tables["base"] = tables["base"][:, :5]
    elif corruption == "type":
        tables["base"] = tables["base"].astype(np.float64)
    else:
        tables["base"][0, -1] = np.nan
    with pytest.raises(ValueError):
        game.pack(tables, 16)


def test_predict_resume_repeat(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    pytest.importorskip("safetensors")
    from nanollm.workshop import bridge_choices as job

    run = job.run
    values, raw = sample()
    groups = {str(i): dict(mode="pairs", part=i) for i in range(len(raw))}
    prefixes = {k: dict(plan=g, sha256=game.stamp(g)) for k, g in groups.items()}
    plan = dict(source=run.source(), tokenizer="demo", revision="trial")
    training = dict(receipt(values), plan=plan, run=dict(parts=prefixes))

    def chunks(*args, reverse=False, **kwargs):
        for k in list(groups)[:: -1 if reverse else 1]:
            yield int(k), k, groups[k]

    seen = []

    def readouts(player, files, states, check, reverse):
        seen.append((reverse, int(states)))
        section = run.enc.partition()[int(states)]
        return {
            name: torch.from_numpy(values[name][section].copy()) for name in game.order(reverse)
        }

    monkeypatch.setattr(p, "PLAYERS", tmp_path / "players.json")
    monkeypatch.setattr(p, "RAW", tmp_path / "logits.json.gz")
    monkeypatch.setattr(
        game, "experiment", lambda study, fit: ({}, [1, 2], training, {"groups": groups})
    )
    monkeypatch.setattr(run.enc, "chunks", chunks)
    monkeypatch.setattr(
        run.enc.common, "encoder", lambda ck: (SimpleNamespace(revision="trial"), "demo")
    )
    monkeypatch.setattr(run.enc.common, "features", lambda net, k, g, c: (k, prefixes[k]))
    monkeypatch.setattr(run.blocks, "Guard", lambda **kw: nullcontext(lambda: None))
    monkeypatch.setattr(run.blocks, "Weights", lambda path: object())
    monkeypatch.setattr(run.backbone, "checkpoint", lambda *args: None)
    monkeypatch.setattr(run, "Player", lambda *args: None)
    monkeypatch.setattr(job, "weights", lambda root, t: None)
    monkeypatch.setattr(job, "readouts", readouts)
    settings = job.inputs("s", "f")
    root, models = tmp_path / "run", tmp_path / "models"
    models.mkdir()
    for reverse in [False, False, True, True]:
        job.predict(root, models, None, settings, reverse=reverse, reserve=1)
    assert seen == [
        (reverse, i) for reverse in (False, True) for _, i in job.sequence(settings[0], reverse)
    ]
    job.record(root, None, settings, verify=False, reserve=1)
    job.record(root, None, settings, verify=True, reserve=1)
    assert game.read_archive(digest(p.RAW)) == raw
    with pytest.raises(ValueError, match="fresh"):
        job.record(root, None, settings, verify=False)
    pin = digest(p.PLAYERS)
    receipt_doc = p.tb.read(p.PLAYERS, pin, game.LIMIT)
    for field in ["order", "tensor", "prefix", "part", "scores"]:
        from copy import deepcopy

        runs = deepcopy(receipt_doc["runs"])
        if field == "prefix":
            runs[1][0][field]["sha256"] = "0" * 64
        else:
            runs[1][0][field] = "changed"
        with pytest.raises(ValueError, match="Different"):
            game.validate_runs(settings[0], runs, raw, training, settings[3])
    job.paths(root, "pairs", 3, False)[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="plan"):
        job.record(root, None, settings, verify=True)


@pytest.mark.skipif(not p.PLAYERS.exists(), reason="Await bridge score traversals")
def test_actual():
    inputs, bank, values = game.verify(digest(p.DATA), digest(p.PLAYERS))
    assert len(inputs["terms"]) == p.tb.COUNT
    assert len(bank) >= 64
    assert set(values) == {"base", *(f"{stage}-{i}" for i in p.SEEDS for stage in p.STAGES)}
    raw = game.read_archive(digest(p.RAW))
    assert len(raw) == 5
    assert sum(v.size for v in game.unpack(raw).values()) == game.SCORES
