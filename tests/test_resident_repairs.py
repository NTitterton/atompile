"""Caching immutable tensors cannot share the fitted projections between proposals."""

from types import SimpleNamespace

import pytest
import torch

from nanollm.workshop import generate, head, onpolicy

pytest.importorskip(
    "triton", reason="The resident MXFP4 block loader uses the Spark GPU environment"
)
from nanollm.workshop import blocks, resident


def test_frozen_reuse_and_fresh_editor_layers(monkeypatch):
    def start(net, folder):
        net.config = SimpleNamespace(num_hidden_layers=3)

    def tensor(net, key, *, rows=None):
        return torch.tensor([1.0])

    def layer(net, i):
        return SimpleNamespace(value=net.tensor(f"model.layers.{i}.proj"))

    monkeypatch.setattr(blocks.Weights, "__init__", start)
    monkeypatch.setattr(blocks.Weights, "tensor", tensor)
    monkeypatch.setattr(blocks.Weights, "layer", layer)
    net = resident.Resident("weights")
    assert net.layer(0) is net.layer(0)
    one = net.layer(2)
    original = one.value
    one.value = None
    other = net.layer(2)
    assert original is other.value and one is not other
    assert net.tensor("model.layers.2.proj", rows=[0]) is not original
    assert net.tensor("model.embed_tokens.weight") is not net.tensor("model.embed_tokens.weight")


def test_replay_rejects_invisible_changes():
    p = head.field_mask("cpu").float()
    p = p / p.sum(-1, keepdim=True)
    tape = generate.Tape(
        torch.ones(4, 9, 5),
        torch.full((4,), 4),
        torch.zeros((4, 6), dtype=torch.long),
        p.repeat(4, 1, 1),
    )
    record = dict(
        codes=tape.codes, lengths=tape.lengths.tolist(), probabilities=tape.probabilities.tolist()
    )
    saved = onpolicy.compact(tape, 4)
    resident.check_tape(tape, record, saved, 4)
    changed = saved["prompt"].clone()
    changed[0, 0, 0] = 0
    with pytest.raises(ValueError, match="hidden states"):
        resident.check_tape(tape, record, {**saved, "prompt": changed}, 4)
    record["probabilities"][1][1][0] += 1e-7
    with pytest.raises(ValueError, match="probabilities"):
        resident.check_tape(tape, record, saved, 4)
