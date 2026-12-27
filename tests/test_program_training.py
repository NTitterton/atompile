"""Prove last-layer query pruning and incremental extension on a real tiny architecture."""

import json

import pytest
import torch
from safetensors.torch import load_file

from nanollm.posttrain.decoder import capture
from nanollm.rival.program import domains
from nanollm.workshop import head, stream

pytest.importorskip("transformers")
from test_decoder import tiny


def setup(seed=412):
    torch.manual_seed(seed)
    model = tiny("gpt-oss")
    tokens = torch.randint(0, 105, (3, 21))
    lengths = torch.tensor([20, 18, 21])
    cache = capture(model, 1, tokens, lengths)
    words = torch.arange(10, 71)
    decoder = head.Editor(
        model.body.layers[-1],
        model.body.norm,
        model.body.rotary_emb,
        model.projection.weight[words].detach(),
        words.tolist(),
        113,
        head.Tuning(4, 8, 6, 1.5),
    )
    return model, tokens, lengths, cache["hidden"], decoder


def test_all_six_logits_and_gradients(tmp_path):
    model, seq, lengths, hidden, editor = setup()
    positions = head.positions(lengths, 6)
    before = model.hidden(seq)
    expected = model.logits(head.take(before, positions))[:, :, editor.tokens]
    allowed = editor.legal
    assert allowed.sum(-1).tolist() == list(map(len, domains()))
    scores = editor.multi(hidden, lengths)
    assert scores.shape == (3, 6, 61)
    assert scores[:, ~allowed].isneginf().all()
    torch.testing.assert_close(expected[:, allowed], scores[:, allowed])
    for col in range(6):
        one = editor.single(hidden, lengths - 5 + col, col)
        torch.testing.assert_close(scores[:, col], one)
    target = torch.tensor([[5, 28, 59, 8, 4, 7], [0, 0, 0, 1, 0, 0], [3, 59, 51, 1, 1, 2]])
    cost = torch.nn.functional.cross_entropy(scores.transpose(1, 2), target)
    optimizer = torch.optim.AdamW(editor.trained(), lr=0.01)
    assert len(editor.trained()) == 10
    cost.backward()
    for layer in [*editor.adapters.values(), editor.action]:
        assert layer.B.grad.isfinite().all() and layer.B.grad.norm() > 0
    optimizer.step()
    repeated = editor.multi(hidden, lengths)
    reference = head.take(model.hidden(seq), positions)
    updated = editor.action(reference, model.logits(reference)[:, :, editor.tokens])
    torch.testing.assert_close(updated[:, allowed], repeated[:, allowed])
    assert not torch.equal(scores, repeated)
    file = tmp_path / "state.safetensors"
    editor.checkpoint(file)
    *_, fresh = setup()
    fresh.restore(load_file(file))
    torch.testing.assert_close(fresh.multi(hidden, lengths), repeated)
    editor.export(tmp_path / "release")
    peft = json.loads((tmp_path / "release/adapter_config.json").read_bytes())
    assert peft["r"] == 4 and peft["rank_pattern"]["lm_head"] == 6
    raw = load_file(tmp_path / "release/adapter_model.safetensors")
    lm = raw["base_model.model.lm_head.lora_B.weight"]
    assert lm.shape == (113, 6)
    assert torch.count_nonzero(lm[:10]) == torch.count_nonzero(lm[71:]) == 0
    assert torch.equal(lm[editor.tokens], editor.action.B)


def test_only_present_and_preceding_tokens_can_contribute():
    _, _, lengths, x, editor = setup()
    z = x.detach().requires_grad_(True)
    scores = editor.multi(z, lengths)
    (gradient,) = torch.autograd.grad(scores[0, 0, 3], z)
    first = int(lengths[0]) - 6
    assert gradient[0, :first].norm() > 0
    assert not gradient[1:].any() and not gradient[0, first + 1 :].any()
    with pytest.raises(ValueError):
        editor.single(z, lengths, -1)
    with pytest.raises(ValueError):
        editor.multi(z, torch.tensor([21, 4, 21]))


@torch.no_grad()
def test_layer_stream_and_leftover_padding():
    model, tokens, _, _, _ = setup()
    b = model.body
    entire = b.embed_tokens(tokens)
    end = torch.tensor([[14], [16], [18]])
    partial = entire[:, :18].clone()
    next_token = head.take(entire, end)
    weights = type("Params", (), dict(config=b.config, rotary=b.rotary_emb))()
    for i, layer in enumerate(b.layers):
        expected = stream.block(weights, layer, entire)
        kv = stream.Prefix(i)
        partial = stream.block(weights, layer, partial, cache=kv)
        states = tuple(torch.nn.functional.pad(t, (0, 0, 0, 1)) for t in kv.data)
        add = stream.Extend(i, states, end)
        next_token = stream.block(weights, layer, next_token, cache=add, pos=end, total=19)
        torch.testing.assert_close(next_token, head.take(expected, end))
        torch.testing.assert_close(partial, expected[:, :18])
        entire = expected
    torch.testing.assert_close(b.norm(entire), model.hidden(tokens))


def test_scope_and_domains():
    from nanollm.workshop import examples, study

    cfg = study.settings()
    assert len(list(examples.units())) == 12
    assert sum(examples.split(seed) == "train" for seed, _ in examples.units()) == 8
    assert cfg["league"]["lanes"] % 6 == 0
    assert cfg["evaluation"]["sessions"] == 96
    with pytest.raises(ValueError):
        examples.split(cfg["league"]["seed"])
    assert not head.field_mask("cpu")[1, 12]
