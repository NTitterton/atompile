"""End-to-end tests on random small native transformers and deterministic toy contests."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from atompile.curriculum import write
from atompile.fetch import atomic_json, digest
from atompile.tasks import Example
from nanollm.posttrain import progress
from nanollm.posttrain.adapter import SparseLoRA
from nanollm.posttrain.arena import Payoffs
from nanollm.posttrain.benchmark import Benchmark
from nanollm.posttrain.boundaries import Dataset, prepare
from nanollm.posttrain.continuation import GROUPS, paths, select_origin
from nanollm.posttrain.decoder import Decoder, LoRAConfig
from nanollm.posttrain.encode import ACTIONS
from nanollm.posttrain.learn import Referee
from nanollm.posttrain.mix import Mix
from nanollm.posttrain.optimize import Engine, schedule
from nanollm.posttrain.runner import optimize

pytest.importorskip("transformers")
from test_decoder import tiny  # noqa: E402


class Codec:
    pad = 0

    @staticmethod
    def prompt(text):
        return list(text.encode())


def synthetic(ex):
    values = np.array([[0.5, -0.8], [0.1, 0.4], [-0.9, -0.8]])
    return Payoffs(ex.actions, values, values >= 0, 0, 0)


def generate(folder, model, role):
    split = "train" if role == "play" else role
    datasets = []
    for task in ("gear", "bearing", "drive", "angle"):
        if role == "play" and task == "angle":
            continue
        name = role + "-" + task
        rows = [
            Example(
                split, split + task, task, "local", name, (i,), f"{name} {i}", ("A", "B", "C"), "A"
            )
            for i in range(5)
        ]
        p = folder / (name + ".parquet")
        write(rows, p)
        prepare(model, 2, 48, p, folder, reserve=0, codec=Codec())
        datasets.append(Dataset.read(folder, model.name, 2, 48, p, split))
    return Mix(datasets, "cpu")


@pytest.mark.parametrize("phase", ["sft", "rl"])
def test_stages_resume_from_tensor_only_checkpoint(tmp_path, phase, monkeypatch):
    monkeypatch.setattr("nanollm.posttrain.score.game_for", synthetic)
    monkeypatch.setattr("nanollm.posttrain.benchmark.game_for", synthetic)
    torch.manual_seed(148)
    model = tiny("gpt-oss")
    # The input vocabulary in this small test must accommodate ASCII bytes.
    model.body.embed_tokens = nn.Embedding(256, 48).requires_grad_(False)
    model.projection = nn.Linear(48, len(ACTIONS) + 5, bias=False).requires_grad_(False)
    train = generate(tmp_path, model, "train")
    play = generate(tmp_path, model, "play")
    valid = generate(tmp_path, model, "validation")
    validation = json.loads(Path("configs/continuation-valid.json").read_bytes())
    validation[phase].update(epochs=2, batch=6)
    referee = Referee(play, outcomes=[synthetic(e) for e in play.rows])
    score = Benchmark(valid.rows, validation["selection"])
    head = SparseLoRA(48, 8, 0, scale=1.25)
    decoder = Decoder(model, LoRAConfig(2, 4, 8), head, torch.arange(len(ACTIONS)))
    origin = tmp_path / "before.safetensors"
    decoder.checkpoint(origin)
    # The inference file folds scale 1.25 into lm_head.A. Start both runs with
    # the same float32 round trip before testing lossless optimizer restart.
    decoder.restore(load_file(origin))
    s, p = score.summarize(*valid.predict(decoder), predictions=True)
    assert set(s["components"]) == set(validation["selection"])
    assert [r["task"] for r in p] == [e.task for e in valid.rows]
    assert s["tasks"]["drive"]["solvable_count"] == 5
    assert s["tasks"]["drive"]["oracle"] > s["tasks"]["drive"]["teacher"]
    assert len(s["moving_groups"]) == 1
    base, _ = valid.predict(decoder, mode="base")
    torch.testing.assert_close(base, valid.predict(decoder, mode="head")[0])
    trained = partial(Engine, decoder, validation, phase, train, play, referee=referee)
    root = tmp_path / "interrupted"
    doc = progress.initialize(root, validation)
    with pytest.raises(ValueError, match="changed"):
        progress.initialize(root, dict(validation, seed=1))
    partial_run = trained()
    assert optimize(partial_run, valid, score, root, doc, max_updates=2) is None
    expected = {k: v.detach().clone() for k, v in progress.trainable(decoder).items()}
    decoder.restore(load_file(origin))
    resumed = trained()
    _, updates, _ = progress.resume(resumed, root, doc)
    assert len(updates) == 2
    for k, v in progress.trainable(decoder).items():
        assert torch.equal(v, expected[k])
        before, after = partial_run.optimizer.state[v], resumed.optimizer.state[v]
        assert before.keys() == after.keys() == {"step", "exp_avg", "exp_avg_sq"}
        assert all(torch.equal(t, after[n]) for n, t in before.items())
    decoder.restore(load_file(origin))
    report = optimize(trained(), valid, score, root, doc)
    assert report["duels"] == (len(play) * 16 * 2 if phase == "rl" else 0)
    assert report["epochs"] == 2
    uninterrupted = tmp_path / "single"
    decoder.restore(load_file(origin))
    key = progress.initialize(uninterrupted, validation)
    optimize(trained(), valid, score, uninterrupted, key)
    a = load_file(root / "epoch-2.safetensors")
    b = load_file(uninterrupted / "epoch-2.safetensors")
    for name in a:
        assert torch.equal(a[name], b[name]), name
    assert not torch.equal(a["lm_head.B"], load_file(origin)["lm_head.B"])
    assert any(torch.count_nonzero(v) for k, v in a.items() if "q_proj.B" in k)
    (root / "epoch-1.safetensors").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Historical"):
        progress.resume(trained(), root, doc)


def test_budget_and_role_gate(tmp_path):
    assert len(list(paths(tmp_path, GROUPS, ["train", "validation"]))) == 10
    assert len(list(paths(tmp_path, GROUPS, ["play"]))) == 3
    assert len(list(paths(tmp_path, GROUPS, ["test"]))) == 4
    assert schedule(0, 10, 0.2) == 0.5
    assert schedule(1, 10, 0.2) == 1.0
    assert schedule(9, 10, 0.2) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        schedule(10, 10, 0.2)


def test_selection_requires_actual_winning_seed(tmp_path):
    models = {}
    for name, value in (("inkling", 0.45), ("gpt-oss", 0.4)):
        folder = tmp_path / "sft" / name
        p = folder / "2" / "best.safetensors"
        p.parent.mkdir(parents=True)
        p.write_bytes(name.encode())
        record = dict(seed=2, epoch=3, score=value)
        result = dict(
            mean=value,
            phase="sft",
            recipe=dict(trial="exp", model=name),
            seeds=[dict(record, sha256=digest(p))],
        )
        src = folder / "result.json"
        atomic_json(src, result)
        models[name] = dict(
            result_sha256=digest(src), mean=value, forward_seconds=10, seeds=[record]
        )
    report = tmp_path / "selection.json"
    atomic_json(report, dict(winner="inkling", models=models, recipe="exp"))
    name, path = select_origin(report, tmp_path)
    assert name == "inkling" and path.read_bytes() == b"inkling"
    atomic_json(report, dict(winner="gpt-oss", models=models, recipe="exp"))
    with pytest.raises(ValueError, match="winner"):
        select_origin(report, tmp_path)
