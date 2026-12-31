"""Test expert lifetime and the native placement path without a CUDA dependency."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nanollm import cli
from nanollm.posttrain import stream_experts as streaming


class Experts(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        cfg.calls.append(weakref.ref(self))

    def install(self, name, tensor):
        self.register_buffer(name, tensor)

    def forward(self, x, indices, weights):
        assert not self.training
        assert set(dict(self.named_buffers())) == set(streaming.PARTS)
        return x + sum(self.buffers()) * weights[:, 0:1] + indices[:, 0:1]


def fixture():
    cfg = SimpleNamespace(num_hidden_layers=2, calls=[])
    model = nn.Module()
    model.model = nn.Module()
    model.model.config = cfg
    model.model.layers = nn.ModuleList()
    with torch.device("meta"):
        for _ in range(2):
            layer = nn.Module()
            layer.mlp = nn.Module()
            layer.mlp.experts = nn.Linear(1, 3)
            layer.self_attn = nn.Linear(2, 2, bias=False)
            model.model.layers.append(layer)
        model.lm_head = nn.Linear(2, 4, bias=False)
    layers = [f"model.layers.{i}" for i in range(2)]
    values = {
        f"{p}.mlp.experts.{k}": torch.tensor(float(i + 1))
        for i, p in enumerate(layers)
        for k in streaming.PARTS
    }
    values.update({f"{p}.self_attn.weight": torch.eye(2) for p in layers})
    values["lm_head.weight"] = torch.ones(4, 2)
    reads = []

    def read(name):
        reads.append(name)
        return values[name]

    data = SimpleNamespace(
        config=cfg,
        rotary=nn.Identity(),
        tensor=read,
        reads=reads,
        index=dict.fromkeys(values, "shard.safetensors"),
    )
    return model, data, values


def meta(name):
    assert name == "gpt-oss"
    return dict(files={"shard.safetensors": {}, "config.json": {}})


def test_release_the_layer_and_read_it_again(monkeypatch):
    monkeypatch.setattr(streaming.backbone, "metadata", meta)
    model, source, _ = fixture()
    bb = streaming.install(model, source, Experts)
    assert bb.name == "gpt-oss" and bb.width == 2 and bb.softcap == 0.0
    assert source.config.calls == []
    assert source.reads == [
        "lm_head.weight",
        "model.layers.0.self_attn.weight",
        "model.layers.1.self_attn.weight",
    ]
    assert all(not p.requires_grad and p.dtype == torch.bfloat16 for p in model.parameters())
    x = torch.zeros(2, 2)
    ids = torch.tensor([[0, 1], [1, 0]])
    weights = torch.tensor([[1.0, 0.0], [0.5, 0.5]])
    for i in (0, 1, 0):
        q = bb.body.layers[i].mlp.experts
        with pytest.raises(RuntimeError, match="inference"):
            q(x, ids, weights)
        with torch.no_grad():
            got = q(x, ids, weights)
        assert torch.equal(got, x + ids[:, 0:1] + (i + 1) * 6 * weights[:, 0:1])
        assert all(ptr() is None for ptr in source.config.calls)
        assert source.reads[-6:] == [q.prefix + s for s in streaming.PARTS]
        assert not q.state_dict()
    assert len(source.config.calls) == 3


@pytest.mark.parametrize("kind", ["missing", "extra", "shard", "wrong shape", "integer", "count"])
def test_reject_wrong_checkpoint_layout(monkeypatch, kind):
    monkeypatch.setattr(streaming.backbone, "metadata", meta)
    model, src, values = fixture()
    if kind == "missing":
        del src.index["model.layers.1.mlp.experts.down_proj_scales"]
    elif kind == "extra":
        src.index["other"] = "shard.safetensors"
    elif kind == "shard":
        src.index["lm_head.weight"] = "../shard.safetensors"
    elif kind == "wrong shape":
        values["lm_head.weight"] = torch.zeros(2, 4)
    elif kind == "integer":
        values["lm_head.weight"] = torch.ones(4, 2, dtype=torch.int8)
    else:
        src.config.num_hidden_layers = 3
    with pytest.raises(ValueError):
        streaming.install(model, src, Experts)
    assert not src.config.calls


def test_stream_only_with_live_model(tmp_path):
    for other in ([], ["--opening", "201"]):
        args = cli.parser().parse_args(
            ["place", str(tmp_path / "output"), "--stream-experts", *other]
        )
        with pytest.raises(ValueError, match="requires --adapter"):
            cli.run(args)
    args = cli.parser().parse_args(["place", "my-design"])
    assert args.stream_experts is False and not list(tmp_path.iterdir())
