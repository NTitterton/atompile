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


def test_supervised_progress_and_admission(tmp_path):
    from nanollm.workshop import supervised
    from nanollm.workshop.study import settings

    h = tiny_fit_reader()
    collect = {"train": list(range(12)), "validation": list(range(12, 16))}
    cfg = dict(settings()["supervise"], batch=2, microbatch=1, warmup=3, epochs=2)

    def work(folder, check):
        model = setup()[-1]
        result = supervised.train(
            tmp_path / folder, model, cfg, collect, {}, check, reader=h, rehearsal=True
        )
        return result, model.weights()

    complete, first = work("ok", lambda: None)
    counter = 0

    def stop():
        nonlocal counter
        counter += 1
        if counter == 24:
            raise RuntimeError("Interrupted")

    with pytest.raises(RuntimeError, match="Interrupted"):
        work("failed", stop)
    resumed, second = work("failed", lambda: None)
    assert complete["updates"] == resumed["updates"] == 12
    for a, b in zip(complete["epochs"], resumed["epochs"], strict=True):
        assert a["train"] == b["train"] and a["validation"] == b["validation"]
    assert all(torch.equal(v, second[k]) for k, v in first.items())
    with pytest.raises(ValueError):
        supervised.chosen(tmp_path / "ok")
    with pytest.raises(ValueError):
        supervised.best(complete["epochs"][:1])


def tiny_fit_reader():
    _, _, lengths, hidden, _ = setup()

    def get(rows, device):
        which = torch.tensor([k % 3 for k in rows])
        return (
            hidden[which].to(device),
            lengths[which].to(device),
            torch.tensor([[6, 0, 59, i % 10, 4, 0] for i in rows], device=device),
        )

    return get


def test_loss_rejects_masked_label():
    from nanollm.workshop.supervised import losses

    *_, editor = setup()
    scores = torch.zeros(2, 6, 61).masked_fill(~editor.legal, -torch.inf)
    ids = torch.zeros(2, 6, dtype=torch.long)
    assert losses(scores, ids).shape == ids.shape
    ids[1, 3] = 11
    with pytest.raises(ValueError):
        losses(scores, ids)


def test_token_targets_do_not_include_final_word():
    from nanollm.workshop import cache

    class Numeric:
        pad = 1000

        def single(self, s):
            return 100 + int(s)

        def encode(self, text):
            if text.startswith("Problem"):
                return [73, 74] + self.encode(text[7:])
            return [self.single(text[i : i + 3]) for i in range(0, len(text), 3)]

        def prompt(self, t):
            return [73, 74]

        def render(self, t):
            return "Problem"

    example = dict(input="info", output="006000059001000015")
    data = cache.tokenize([example], Numeric())
    assert data["lengths"].tolist() == [7]
    assert data["labels"].tolist() == [[6, 0, 59, 1, 0, 15]]
    assert data["input_ids"][0, :8].tolist() == [73, 74, 106, 100, 159, 101, 100, 1000]
    with pytest.raises(ValueError):
        cache.file_for(None, 123, "foo", 0)
    with pytest.raises(ValueError):
        cache.microbatches(0, 2)
