"""Round-trip the public screens, test exactly representable states and compare to Torch."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from atompile.fetch import digest
from nanollm.gears import cycle_inputs as states
from nanollm.gears import cycle_picker as cp
from nanollm.gears.cycle_game import Competition, ProposalSet


@pytest.fixture
def demo():
    data = json.loads(Path("examples/drive/cycle-play.json").read_bytes())["episode"]
    return data, ProposalSet.from_row(data)


@pytest.fixture
def blank():
    w = {k: np.zeros(v) for k, v in cp.shapes("screen").items()}
    w["feature_norm.scale"].fill(1)
    return w


def test_observation_table_has_no_hidden_labels(demo, monkeypatch):
    row, request = demo
    h = np.arange(cp.WIDTH, dtype=np.float32).reshape(1, -1) % 47
    x = states.Inputs((request,), (row["mesh"],), h)
    table = x.to_table()
    assert table.schema.equals(states.SCHEMA) and table.column_names == [
        "id",
        "prompt",
        "mesh",
        "proposals",
        "hidden",
    ]
    assert "trials" not in table["proposals"][0].as_py()[0]

    class Reader:
        def schema(self, *args):
            return table.schema

        def batches(self, *args):
            return table.to_batches()

    monkeypatch.setitem(states.ROWS, "train", 1)
    loaded = states.Inputs.read(Reader(), "train")
    x.check_against(loaded)
    assert isinstance(loaded.requests[0], ProposalSet)
    with pytest.raises(ValueError, match="Inexact"):
        replace(x, hidden=h + np.float32(1e-6))
    with pytest.raises(ValueError, match="Different"):
        x.check_against(replace(x, hidden=h + 1))
    with pytest.raises(ValueError, match="Shuffled"):
        replace(x, meshes=("bad",))
    with pytest.raises(ValueError, match="Shuffled"):
        replace(
            x, requests=(request, request), meshes=(row["mesh"],) * 2, hidden=np.tile(h, (2, 1))
        )


def test_load_and_validate_policy(tmp_path, blank, demo):
    weights = tmp_path / "policy.safetensors"
    save_file(blank, weights)
    loaded = cp.CyclePicker.open(weights, branch="screen", sha256=digest(weights))
    choice = loaded.choose(demo[1])
    assert choice.index == 0 and choice.code == "121"
    assert choice.probabilities == pytest.approx([0.2] * 5)
    with pytest.raises(ValueError, match="Different cycle policy"):
        cp.CyclePicker.open(weights, branch="screen", sha256="f" * 64)
    with pytest.raises(ValueError, match="architecture"):
        cp.CyclePicker.open(weights, branch="joint", sha256=digest(weights))
    with pytest.raises(TypeError):
        loaded.choose(demo[0])
    with pytest.raises(ValueError):
        cp.CyclePicker("screen", dict(blank, extra=blank["base"]))
    blank["base"][0, 0] = 1
    with pytest.raises(ValueError, match="seeds"):
        cp.CyclePicker("screen", blank)
    blank["base"][0, 0] = 0
    blank["feature_norm.scale"][2, 0] = 0
    with pytest.raises(ValueError, match="normalization"):
        cp.CyclePicker("screen", blank)


@pytest.mark.parametrize("branch", cp.BRANCHES)
def test_numpy_with_nonzero_readouts(branch, demo):
    torch = pytest.importorskip("torch")
    train = pytest.importorskip("nanollm.posttrain.cycle_policy", exc_type=ModuleNotFoundError)
    cfg = json.loads(Path("configs/cycle-league.json").read_bytes())["training"]
    assert cfg["seeds"] == list(cp.SEEDS)
    assert (cfg["hidden"], cfg["rank"], cfg["temperature"], cfg["clip"], cfg["screen_anchor"]) == (
        cp.HIDDEN,
        cp.RANK,
        1,
        cp.CLIP,
        cp.ANCHOR,
    )
    init = json.loads(Path("reports/portfolio-choices.json").read_bytes())["weights"]
    _, q = demo
    rng = np.random.default_rng(102)
    items = [
        replace(q, short=tuple(map(tuple, rng.normal(size=np.shape(q.short))))) for _ in range(6)
    ] + [q]
    z = torch.tensor(rng.normal(size=(len(items), cp.WIDTH)), dtype=torch.float64)
    batch = train.Observations.from_views(items, z)
    expected = []
    members = []
    for seed in cp.SEEDS:
        net = train.Policy(branch, cfg, init, seed)
        x = net.prepare(batch, fit=True)
        with torch.no_grad():
            for p in net.parameters():
                p.normal_(std=0.08, generator=train.generator(seed, 123))
            expected.append(net(x).exp()[-1].numpy())
            members.append(net.state_dict())
    weights = {k: np.stack([d[k].numpy() for d in members]) for k in members[0]}
    head = cp.CyclePicker(branch, weights)
    h = z[-1].numpy()
    result = head.choose(q, hidden=h if branch == "joint" else None)
    np.testing.assert_allclose(result.members, expected, rtol=1e-12, atol=1e-13)
    assert result.index == train.combine(np.array(expected)[:, None])[0]
    if branch == "screen":
        with pytest.raises(ValueError, match="short"):
            head.choose(q, hidden=h)
    else:
        for invalid in (None, h[:-1], np.full(cp.WIDTH, np.nan)):
            with pytest.raises(ValueError, match="state"):
                head.choose(q, hidden=invalid)


def test_observe_one_player_only(demo, blank):
    pytest.importorskip("pettingzoo")
    from nanollm.cycle_duel import CycleDuel

    row, q = demo
    env = CycleDuel(Competition([row]))
    views, _ = env.reset(seed=24)
    blank["base"][:, 2] = 0.7
    model = cp.CyclePicker("screen", blank)
    assert model.act(views["left"]) == model.choose(q).index
    end, *_ = env.step({k: model.act(view) for k, view in views.items()})
    with pytest.raises(ValueError, match="Reset"):
        model.act(end["right"])
    env.close()


def test_fit_from_public_rows_and_simulator_grades(tmp_path, demo, monkeypatch):
    import importlib

    torch = pytest.importorskip("torch")
    train = pytest.importorskip("nanollm.posttrain.cycle_policy", exc_type=ModuleNotFoundError)
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    refit = importlib.import_module("fit_cycles")
    export = importlib.import_module("league_export")
    cfg = json.loads(Path("configs/cycle-league.json").read_bytes())["training"]
    initial = json.loads(Path("reports/portfolio-choices.json").read_bytes())["weights"]
    cfg = dict(cfg, epochs=2, batch=2)
    row, menu = demo
    with pytest.raises(ValueError, match="different prompt"):
        refit.rewards(
            [menu], [dict(row, proposals=[dict(p, logp=p["logp"] - 1) for p in row["proposals"]])]
        )
    opt = refit.rewards([menu], [row])[0]
    n = 6
    rewards = np.stack([np.roll(opt, i, axis=0) for i in range(n)])
    y = train.Feedback(rewards, cfg)
    rng = np.random.default_rng(84)
    import atompile.tasks as tasks

    menus = []
    for i in range(n):
        msg = menu.prompt + " " + str(i)
        menus.append(replace(menu, prompt=msg, id=tasks.fingerprint(msg)))
    h = rng.integers(-10, 11, (n, cp.WIDTH)).astype(np.float32)
    public = states.Inputs(tuple(menus), (row["mesh"],) * n, h)
    x = refit.convert(public)
    for name in cp.BRANCHES:
        raw, history = refit.fit(name, "duel", cfg, initial, x, y)
        for r in history.values():
            assert sum(c["duels"] for c in r["curve"]) == n * 2 * cfg["group"]
        path = tmp_path / (name + ".safetensors")
        path.write_bytes(raw)
        model = cp.CyclePicker.open(path, branch=name, sha256=digest(path))
        probs = {}
        prefix = name + ".duel"
        members = []
        for seed in cp.SEEDS:
            net = train.Policy(name, cfg, initial, seed)
            assert history[str(seed)]["curve"] == list(train.run(net, x, y, "duel", seed))
            with torch.no_grad():
                scores = net(net.prepare(x)).exp().numpy()
            members.append(scores)
            probs[f"{prefix}.{seed}"] = scores
        winners = {k: train.combine([p]) for k, p in probs.items()}
        winners[prefix] = train.combine(members)
        gold = {q.id: {k: q.codes[v[i]] for k, v in winners.items()} for i, q in enumerate(menus)}
        info = dict(choices=gold, probabilities=probs)
        assert export.compare(model, public, info)["scores"] == n * 3 * 5
        choices = refit.predict(model, public)
        assert all(gold[k][prefix] == v["code"] for k, v in choices.items())
        gold[menus[4].id][prefix] = "invalid"
        with pytest.raises(ValueError, match="probabilities"):
            export.compare(model, public, info)
