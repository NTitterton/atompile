"""Toggle the prompt vector, physical addresses and the training objective independently."""

import copy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cp = pytest.importorskip("nanollm.posttrain.coordinate_policy", exc_type=ModuleNotFoundError)


def example():
    with gzip.open("examples/drive/cycle-questions.jsonl.gz", "rt") as f:
        rows = [json.loads(next(f)) for _ in range(16)]
    h = torch.randn(16, 2880, generator=cp.game.generator(42, 2))
    cfg = json.loads(Path("configs/placement-coordinates.json").read_bytes())
    cfg["optimization"].update(batch=8, epochs=2)
    return rows, h, cfg


def test_paired_initialization_and_input_isolation():
    rows, h, cfg = example()
    rows = [dict(prompt=r["prompt"]) for r in rows]
    by_name = cfg["variants"]
    nets = {k: cp.Network(cfg, k, 617) for k in by_name}
    x = {k: cp.Batch.read(rows, h if spec["states"] else None, spec) for k, spec in by_name.items()}
    assert all(torch.equal(z.context, x["index"].context) for z in x.values())
    assert torch.equal(x["geometry"].moves, x["spatial"].moves)
    assert not torch.equal(x["index"].moves, x["spatial"].moves)
    assert x["geometry"].hidden is None
    for key, net in nets.items():
        for k, v in net.named_parameters():
            assert torch.equal(v, nets["spatial"].state_dict()[k])
        if key != "geometry":
            with pytest.raises(ValueError):
                net.forecast(x[key])
        net.fit_scale(x[key])
        assert torch.allclose(net.forecast(x[key]).exp(), torch.full((16, 75), 1 / 75))
    with pytest.raises(ValueError):
        nets["spatial"].fit_scale(x["spatial"])
    with pytest.raises(ValueError):
        cp.Batch.read(rows, h, by_name["geometry"])
    with pytest.raises(ValueError):
        nets["geometry"].forecast(x["index"])


@pytest.mark.parametrize("mode", ["index", "geometry", "spatial"])
def test_joint_training_and_permutation(mode):
    rows, h, cfg = example()
    x = cp.Batch.read(rows, None if mode == "geometry" else h, cfg["variants"][mode])
    m = cp.Network(cfg, mode, 617)
    t = cp.game.Outcomes(np.random.default_rng(635).uniform(size=(16, 75, 4)))
    s = list(cp.train(m, x, t, cfg, 617, "sft"))
    assert s[1]["updates"] == 2 and s[1]["samples"] == 0
    actual = m.forecast(x)
    assert actual.std() > 0
    perm = torch.randperm(75, generator=cp.game.generator(1635, 11))
    y = cp.Batch(x.context, x.moves[:, perm], x.hidden)
    assert torch.allclose(m.forecast(y), actual[:, perm], atol=2e-6, rtol=0)
    for stage in ("league", "direct"):
        a = copy.deepcopy(m)
        history = list(cp.train(a, x, t, cfg, 617, stage))
        assert not torch.equal(a.forecast(x), actual)
        assert all(e["samples"] == 256 for e in history)
        assert sum(e["duels"] for e in history) == (512 if stage == "league" else 0)
        if x.hidden is not None:
            assert torch.equal(m.scale, a.scale) and torch.equal(m.center, a.center)


@pytest.mark.parametrize("mode", ["index", "geometry", "spatial"])
def test_numpy_selector(mode, tmp_path):
    from atompile.fetch import digest
    from nanollm.gears.coordinate_picker import SEEDS, CoordinatePicker

    rows, h, cfg = example()
    h = h.bfloat16().float()
    x = cp.Batch.read(rows, None if mode == "geometry" else h, cfg["variants"][mode])
    signals = cp.game.Outcomes(np.random.default_rng(417).uniform(size=(16, 75, 4)))
    models = []
    for seed in SEEDS:
        net = cp.Network(cfg, mode, seed)
        list(cp.train(net, x, signals, cfg, seed, "sft"))
        models.append(net)
    stacked = {
        key: np.stack([m.state_dict()[key].numpy() for m in models])
        for key in models[0].state_dict()
    }
    current = CoordinatePicker(mode, stacked)
    path = tmp_path / "p.safetensors"
    path.write_bytes(current.serialize())
    saved = CoordinatePicker.open(path, mode=mode, sha256=digest(path))
    assert saved.serialize() == current.serialize()
    states = None if mode == "geometry" else h.numpy()
    expected = torch.stack([m.forecast(x).exp() for m in models]).double().mean(0).numpy()
    text = [q["prompt"] for q in rows]
    actual = saved.predict(text, hidden=states)
    assert np.allclose(actual, expected, rtol=1e-6, atol=1e-8)
    chosen = saved.choose(text[0], hidden=None if states is None else states[0])
    assert chosen.code == cp.ta.CODES[chosen.index] and np.allclose(chosen.probabilities, actual[0])
    assert np.allclose(
        [chosen.span_angstrom, chosen.axial_angstrom, chosen.tooth_offset],
        cp.coords.parse(text[0]).poses[chosen.index],
    )
    with pytest.raises(ValueError):
        saved.predict(text, hidden=h.numpy() if mode == "geometry" else None)
    with pytest.raises(ValueError):
        CoordinatePicker.open(
            path, mode="spatial" if mode != "spatial" else "index", sha256=digest(path)
        )
    with pytest.raises(ValueError):
        CoordinatePicker.open(path, mode=mode, sha256="a" * 64)
    stacked["common.bias"][1, 1] = np.nan
    with pytest.raises(ValueError):
        CoordinatePicker(mode, stacked)


def test_portable_league_handles_observations_and_frozen_choices(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import coordinate_export as export

    rows, h, cfg = example()
    for i, row in enumerate(rows):
        row["id"] = str(i)
    key = "geometry.league"
    x = cp.Batch.read(rows, None, cfg["variants"]["geometry"])
    nets = {s: cp.Network(cfg, "geometry", s) for s in export.pick.SEEDS}
    player = export.combine("geometry", nets)
    with pytest.raises(ValueError):
        export.combine("geometry", dict(reversed(nets.items())))
    with pytest.raises(ValueError):
        export.combine("index", nets)
    with pytest.raises(ValueError):
        export.combine("geometry", {s: nets[617] for s in nets})
    seen = {
        "codes": np.array(cp.ta.CODES, np.int16)[:, None],
        "action_mask": np.ones(75, np.int8),
        "hidden": h[0].numpy(),
        "observation": np.frombuffer(rows[0]["prompt"].encode() + bytes(64), np.uint8),
    }
    assert player.act(seen) == 0
    bad = seen["action_mask"].copy()
    bad[0] = 0
    with pytest.raises(ValueError):
        player.act(dict(seen, action_mask=bad))
    with pytest.raises(ValueError):
        player.act(dict(seen, codes=seen["codes"][::-1]))
    saved = [{key: cp.ta.CODES[0]} for _ in rows]
    stats, err = export.compare(player, key, nets, rows, saved, None, x)
    assert stats["requests"] == len(rows) and stats["probabilities"] == 75 * len(rows)
    assert err < 1e-7
    saved[-1][key] = cp.ta.CODES[1]
    with pytest.raises(ValueError, match="Changed"):
        export.compare(player, key, nets, rows, saved, None, x)


def test_native_replay_uses_all_exported_weights(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import coordinate_export as export

    rows, h, cfg = example()
    batch = cp.Batch.read(rows, h, cfg["variants"]["spatial"])
    nets = {s: cp.Network(cfg, "spatial", s) for s in export.pick.SEEDS}
    for v in nets.values():
        v.fit_scale(batch)
    player = export.combine("spatial", nets)
    export.restore_forecast(player, nets, batch)
    player._weights["candidate.weight"][0, 0, 0] += 0.1
    with pytest.raises(ValueError, match="Changed exported"):
        export.restore_forecast(player, nets, batch)


def test_training_choice_is_authoritative(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import coordinate_export as export

    rows, h, cfg = example()
    for i, row in enumerate(rows):
        row["id"] = str(i)
    batch = cp.Batch.read(rows, h, cfg["variants"]["spatial"])
    nets = {s: cp.Network(cfg, "spatial", s) for s in export.pick.SEEDS}
    for v in nets.values():
        v.fit_scale(batch)
    player = export.combine("spatial", nets)
    key = "spatial.sft"
    saved = [{key: cp.ta.CODES[0]} for _ in rows]
    p = export.restore_forecast(player, nets, batch)
    monkeypatch.setattr(player, "predict", lambda *args, **kwargs: p)
    p[0, 1] += 1e-8
    p[0, 0] -= 1e-8
    record, _ = export.compare(player, key, nets, rows, saved, h.numpy(), batch)
    assert record["numpy_changes"] == [
        dict(id="0", native=cp.ta.CODES[0], numpy=cp.ta.CODES[1], max_gap=1e-6)
    ]
    # Even within the probability tolerance an unambiguous change is invalid.
    p[0, 1] += 3e-6
    p[0, 0] -= 3e-6
    with pytest.raises(ValueError, match="outside"):
        export.compare(player, key, nets, rows, saved, h.numpy(), batch)
