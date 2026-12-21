"""Checks with tiny tensors, independent of the two public checkpoint downloads."""

import json

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from atompile.curriculum import write
from atompile.fetch import atomic_json, digest
from atompile.tasks import Example

pytest.importorskip("tokenizers")

from nanollm.posttrain.adapter import (
    Readout,
    Replay,
    SparseLoRA,
    cap,
    check_disjoint,
    cross_entropy,
)
from nanollm.posttrain.arena import Payoffs, duel
from nanollm.posttrain.briefs import draw, operating_point
from nanollm.posttrain.encode import ACTIONS, save, signature, token_batches
from nanollm.posttrain.learn import Batch, Referee, gradient_loss, self_play, supervised
from nanollm.posttrain.score import Evaluation


def head():
    return Readout(torch.zeros(len(ACTIONS), 8), torch.arange(len(ACTIONS)), len(ACTIONS) + 3, 0)


def example(i, split="train", task="force"):
    return Example(
        split,
        split + "/group",
        task,
        "fake",
        "file",
        (i,),
        f"Question {i}",
        ("A", "B"),
        "AB"[i % 2],
    )


def data(n, split="train", task="force"):
    h = torch.eye(8)[torch.arange(n) % 2]
    return Replay([example(i, split, task) for i in range(n)], h, torch.zeros(n), [])


def test_partition_matches_all_token_gradients():
    torch.manual_seed(33)
    ids = torch.tensor([8, 5, 2, 1])
    hidden = torch.randn(3, 8)
    model = SparseLoRA(8, 3, 4, scale=0.4, outputs=4)
    model.B.data.normal_()
    raw = torch.randn(3, 19)
    mask = torch.ones(3, 4, dtype=torch.bool)
    mask[0, 2] = False
    mask[2, 1] = False
    y = torch.tensor([1, 2, 3])
    bg = cap(raw, 4)
    bg[:, ids] = -torch.inf
    edited = model(hidden, raw[:, ids])
    loss = cross_entropy(edited, bg.logsumexp(-1), mask, y, 0.2)
    matrix = torch.zeros(19, 8)
    matrix[ids] = model.B @ model.A * 0.4
    full = cap(raw + hidden @ matrix.T, 4)
    true = 0.8 * torch.nn.functional.cross_entropy(
        full[:, ids].masked_fill(~mask, -torch.inf), y, reduction="none"
    ) + 0.2 * torch.nn.functional.cross_entropy(full, ids[y], reduction="none")
    assert torch.allclose(loss, true, atol=1e-6)
    g = torch.autograd.grad(loss.sum(), list(model.parameters()))
    ref = torch.autograd.grad(true.sum(), list(model.parameters()))
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g, ref, strict=True))


def test_saved_adapter_expands_only_permitted_rows(tmp_path):
    h = head()
    m = SparseLoRA(8, 3, 0, scale=0.55)
    m.B.data.normal_()
    m.checkpoint(tmp_path / "short.safetensors")
    clone = SparseLoRA.read(tmp_path / "short.safetensors", h)
    x = torch.randn(3, 8)
    y = h.native(x)
    assert torch.allclose(clone(x, y), m(x, y), atol=1e-6)
    m.export(tmp_path, "inkling", h)
    full = load_file(tmp_path / "adapter_model.safetensors")
    b = full["base_model.model.lm_head.lora_B.weight"]
    a = full["base_model.model.lm_head.lora_A.weight"]
    assert not b[len(ACTIONS) :].any()
    assert torch.allclose(x @ (b[h.tokens] @ a).T, clone(x, y), atol=1e-6)
    conf = json.loads((tmp_path / "adapter_config.json").read_text())
    assert conf["lora_alpha"] == conf["r"] == 3


def test_training_learns_and_validates():
    torch.manual_seed(11)
    h = head()
    train = Batch(data(32), h, "cpu")
    settings = dict(
        rank=3, lr=0.025, weight={"science": 1.0}, epochs=9, batch=8, decay=0.01, full_weight=0.05
    )
    model = train.init_model(settings, h)
    steps = list(supervised(model, train, settings))
    assert steps[-1]["loss"] < steps[0]["loss"]
    scores = Evaluation(train.rows, {"science": 1})
    summary, records = scores.summarize(train.project(model), train.other, predictions=True)
    assert summary["score"] == 1 and len(records) == len(train)
    assert summary["tasks"]["force"]["random_accuracy"] == 0.5


def test_replay_order_hashes_and_split(tmp_path):
    f = tmp_path / "inkling"
    f.mkdir()
    table = tmp_path / "data.parquet"
    sample = data(4)
    write(sample.rows, table)
    save({"test": torch.zeros(2)}, f / "readout.safetensors")
    info = dict(
        **signature("inkling"),
        input_sha256=digest(table),
        rows=4,
        prompt_tokens=17,
        block=4,
        batch_budget=32,
    )
    folder = f / digest(table)[:20]
    atomic_json(folder / "recipe.json", info)
    ids = torch.tensor([0, 3, 1, 2])

    def cached(idx):
        piece = folder / "000000.safetensors"
        save({"index": idx, "hidden": sample.hidden[idx], "other_log_z": sample.other[idx]}, piece)
        item = dict(file=piece.name, sha256=digest(piece), count=4, tokens=17, seconds=0.2)
        atomic_json(
            folder / "complete.json",
            dict(**info, shards=[item], head_sha256=digest(f / "readout.safetensors")),
        )
        return piece

    piece = cached(ids)
    ordered = Replay.read(f, [table], "train", head())
    assert torch.equal(ordered.hidden, sample.hidden)
    with pytest.raises(ValueError, match="Incompatible"):
        Replay.read(f, [table], "test", head())
    piece.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Damaged"):
        Replay.read(f, [table], "train", head())
    cached(torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError, match="duplicate"):
        Replay.read(f, [table], "train", head())
    with pytest.raises(ValueError, match="Validation group"):
        check_disjoint(sample, sample)
    with pytest.raises(ValueError, match="Prompt repeated"):
        check_disjoint(sample, data(4, "validation"))


def test_opposing_robust_rewards_and_update():
    torch.manual_seed(11)
    game = Payoffs(
        ("A", "B"), np.array([[0.9, -1], [0.4, 0.4]]), np.array([[True, False], [True, True]]), 0, 0
    )
    assert game.teacher == "A" and game.robust.argmax() == 1
    h = head()
    play = Batch(data(48, task="gear"), h, "cpu")
    train = Batch(data(10), h, "cpu")
    main = play.init_model({"rank": 4}, h)
    referee = Referee(play, [game] * len(play))
    a, b, _, _ = referee.match(torch.tensor([1]), torch.tensor([[1]]), torch.tensor([[0]]))
    assert a.item() > 0.5 and a.item() == -b.item()
    assert np.isclose(a.item(), game.play("B", "A")[0])
    assert duel(0, 0) == (0, 0)
    plan = {
        "rl": dict(
            lr=0.02,
            group=10,
            temperature=1.0,
            epochs=4,
            batch=12,
            kl=0.02,
            entropy=0.01,
            rehearsal=0,
        )
    }
    steps = list(self_play(main, play, train, plan, referee=referee))
    assert sum(r["duels"] for r in steps) == 4 * 10 * 48
    assert (play.project(main)[:, 1] > play.project(main)[:, 0]).all()
    with pytest.raises(ValueError, match="independent"):
        gradient_loss(None, None, torch.zeros(1, 1), None, 0, 0)


def test_splits_briefs_and_batches():
    for task, obj in (("gear", "B8-B8"), ("bearing", "A5x17")):
        supervised_ids = {operating_point(b) for b in draw("train", task, obj, 150, "seed")}
        match_ids = {operating_point(b) for b in draw("play", task, obj, 140, "seed")}
        assert len(supervised_ids) == 150
        assert not supervised_ids & match_ids
    batches = list(token_batches([(0, [1, 2]), (1, [3, 4]), (2, [1, 2, 3]), (3, [1] * 4)], 6))
    assert [len(b) for b in batches] == [2, 1, 1]
    with pytest.raises(ValueError, match="larger"):
        list(token_batches([(0, [0, 1, 2])], 2))
    with pytest.raises(ValueError, match="Bad training mixture"):
        Batch(data(5), head(), "cpu").weight({"bearing": 1})
