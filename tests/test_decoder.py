import json
import re

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from nanollm.posttrain.adapter import Readout, SparseLoRA, cross_entropy
from nanollm.posttrain.backbone import Backbone
from nanollm.posttrain.decoder import (
    AdaptedLinear,
    Decoder,
    LoRAConfig,
    boundary,
    capture,
    load_head,
)

pytest.importorskip("transformers")


def tiny(name):
    shape = dict(
        vocab_size=113,
        hidden_size=48,
        num_hidden_layers=6,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=16,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        attn_implementation="eager",
        experts_implementation="eager",
    )
    if name == "inkling":
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopTextConfig,
            Inkling2LoopTextModel,
        )

        config = Inkling2LoopTextConfig(
            **shape,
            unpadded_vocab_size=110,
            moe_intermediate_size=24,
            n_routed_experts=4,
            swa_head_dim=16,
            swa_num_attention_heads=3,
            swa_num_key_value_heads=1,
            sliding_window_size=16,
            rel_extent=16,
            n_layers_per_attn_res_block=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_gate_rank=12,
            loop_num_passes=2,
            eos_token_id=110,
        )
        body = Inkling2LoopTextModel(config)
        cap = 30.0
    else:
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssConfig, GptOssModel

        config = GptOssConfig(
            **shape,
            intermediate_size=32,
            num_local_experts=4,
            sliding_window=12,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )
        body = GptOssModel(config)
        cap = 0.0
    return Backbone(name, body, nn.Linear(48, 113, bias=False), cap)


@pytest.mark.parametrize("name", ["inkling", "gpt-oss"])
def test_boundary_matches_native_model_and_gradients(name, tmp_path):
    torch.manual_seed(279)
    model = tiny(name)
    x = torch.randint(0, 105, (3, 19))
    n = torch.tensor([12, 19, 16])
    boundary_cache = capture(model, 2, x, n)
    tokens = torch.tensor([1, 3, 8, 14, 45])
    head = SparseLoRA(model.width, 4, model.softcap, outputs=len(tokens), scale=1.8)
    stacked = Decoder(model, LoRAConfig(2, 3, 6), head, tokens)
    assert len(stacked.trained()) == 18
    torch.testing.assert_close(stacked.hidden(boundary_cache), boundary_cache["reference"])
    scores, other = stacked(boundary_cache)
    full = model.logits(boundary_cache["reference"])
    torch.testing.assert_close(scores, full[:, tokens])
    torch.testing.assert_close(other, full.index_fill(-1, tokens, -torch.inf).logsumexp(-1))
    native = model.projection.weight.clone()
    before = stacked.weights()
    lr = torch.optim.AdamW(stacked.trained(), lr=0.005)
    allowed = torch.ones_like(scores, dtype=torch.bool)
    loss = cross_entropy(scores, other, allowed, torch.tensor([0, 2, 3]), 0.2)
    loss.mean().backward()
    for key, adapter in stacked.adapters.items():
        assert adapter.B.grad is not None and adapter.B.grad.norm() > 0, key
    lr.step()
    assert torch.equal(model.projection.weight, native)
    assert not torch.equal(stacked(boundary_cache)[0], scores)
    # Injected projections must also work on a fresh ordinary forward pass.
    last = model.hidden(x)[torch.arange(len(n)), n - 1]
    torch.testing.assert_close(last, stacked.hidden(boundary_cache))
    path = tmp_path / "adapter.safetensors"
    stacked.checkpoint(path)
    weights = load_file(path)
    assert weights.keys() == before.keys()
    stacked.restore(weights)
    torch.testing.assert_close(last, stacked.hidden(boundary_cache))
    folder = tmp_path / "peft"
    stacked.export(folder)
    config = json.loads((folder / "adapter_config.json").read_bytes())
    dense = load_file(folder / "adapter_model.safetensors")
    assert re.fullmatch(config["target_modules"], "lm_head")
    assert all(re.fullmatch(config["target_modules"], path) for path in stacked.adapters)
    assert len(dense) == 18
    col = dense["base_model.model.lm_head.lora_B.weight"]
    assert col.shape == (113, 4)
    torch.testing.assert_close(col[tokens], weights["lm_head.B"])
    assert col.index_fill(0, tokens, 0).count_nonzero() == 0
    if name == "inkling":
        with pytest.raises(ValueError, match="post-loop"):
            boundary(model, 3)


def test_scaled_output_and_low_rank_shapes(tmp_path):
    head = SparseLoRA(8, 2, 0, outputs=3, scale=2.0)
    path = tmp_path / "base.safetensors"
    head.checkpoint(path)
    native = Readout(torch.rand(3, 8), torch.tensor([0, 4, 1]), 10, 0)
    start = load_head(native, 7.0, path)
    torch.testing.assert_close(start.matrices()["A"], head.matrices()["A"])
    with pytest.raises(ValueError):
        AdaptedLinear(nn.Linear(3, 4), 5, 5)


@pytest.mark.parametrize("name", ["inkling", "gpt-oss"])
def test_real_peft_reader_roundtrip(tmp_path, name, monkeypatch):
    import copy

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    peft = pytest.importorskip("peft")
    torch.manual_seed(777)
    template = tiny(name)
    if name == "gpt-oss":
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

        model = GptOssForCausalLM(template.body.config).eval()
        body = model.model
    else:
        from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopForConditionalGeneration,
        )

        cfg = Inkling2LoopConfig(
            text_config=template.body.config,
            vision_config={
                "model_type": "inkling2_vision",
                "hidden_size": 48,
                "text_hidden_size": 48,
                "num_attention_heads": 3,
                "num_hidden_layers": 1,
                "posemb_grid_size": 8,
                "adapter_merge_size": 2,
                "adapter_hidden_size": 32,
            },
            attn_implementation="eager",
        )
        model = Inkling2LoopForConditionalGeneration(cfg).eval()
        body = model.model.language_model
    original = copy.deepcopy(model)
    backbone = Backbone(name, body, model.lm_head, template.softcap)
    x = torch.randint(0, 100, (2, 17))
    lengths = torch.tensor([17, 13])
    inputs = capture(backbone, 2, x, lengths)
    tokens = torch.tensor([12, 28, 63, 69])
    head = SparseLoRA(48, 4, template.softcap, scale=1.7, outputs=len(tokens))
    decoder = Decoder(backbone, LoRAConfig(2, 3, 6), head, tokens)
    with torch.no_grad():
        for a in [*decoder.adapters.values(), head]:
            a.B.normal_(std=0.08)
        scores, other_log_z = decoder(inputs)
        folder = tmp_path / "peft"
        decoder.export(folder)
        restored = peft.PeftModel.from_pretrained(original, str(folder), local_files_only=True)
        restored.eval()
        logits = restored(input_ids=x, use_cache=False).logits[
            torch.arange(len(lengths)), lengths - 1
        ]
        torch.testing.assert_close(scores, logits[:, tokens])
        torch.testing.assert_close(
            other_log_z, logits.index_fill(-1, tokens, -torch.inf).logsumexp(-1)
        )


@pytest.mark.parametrize("name", ["inkling", "gpt-oss"])
def test_boundary_cache_alignment_and_integrity(name, tmp_path):
    from atompile.curriculum import write
    from atompile.tasks import Example
    from nanollm.posttrain.boundaries import Dataset, parity, prepare

    class Codec:
        pad = 1

        @staticmethod
        def prompt(text):
            return [ord(c) - 30 for c in text]

    torch.manual_seed(682)
    model = tiny(name)
    root = tmp_path / "boundaries"
    src = tmp_path / "sample.parquet"
    prompts = ["short", "longer text", "abc 0", "fourth test", "abc 1"]
    items = [
        Example("train", "group", "angle", "test", "data", (), prompt, ("A", "B"), "B")
        for prompt in prompts
    ]
    write(items, src)
    recipe = prepare(model, 2, 23, src, root, reserve=1, codec=Codec())
    assert recipe["tokens"] == sum(map(len, prompts))
    assert recipe == prepare(model, 2, 23, src, root, reserve=1, codec=Codec())
    group = Dataset.read(root, name, 2, 23, src, "train")
    assert group.rows == items
    assert len(group.batches) == 2
    head = SparseLoRA(48, 4, model.softcap, outputs=2, scale=group.scale)
    decoder = Decoder(model, LoRAConfig(2, 4, 8), head, torch.tensor([1, 3]))
    checks = parity(decoder, [group], all_batches=True)
    assert max(r["relative_error"] for r in checks) == 0
    with pytest.raises(ValueError, match="Wrong split"):
        Dataset.read(root, name, 2, 23, src, "test")
    batch = group.batches[-1]
    batch.path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Damaged"):
        batch.read("cpu")
    with pytest.raises(ValueError, match="Changed partial"):
        prepare(model, 2, 23, src, root, reserve=1, codec=Codec())


def test_placement_only_peft(tmp_path, monkeypatch):
    import importlib
    from pathlib import Path

    from safetensors.torch import save_file

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    peft = pytest.importorskip("peft")
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssForCausalLM

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    export = importlib.import_module("turn_export")
    base = GptOssForCausalLM(tiny("gpt-oss").body.config).eval()
    gen = torch.Generator().manual_seed(1354)
    tokens = torch.randperm(113, generator=gen)[:75]
    head = Readout(base.lm_head.weight.detach()[tokens], tokens, 113, 0)
    model = SparseLoRA(48, 12, 0, scale=0.14781, outputs=75)
    folder = tmp_path / "narrow"
    hidden = torch.randn(32, 48, generator=gen)
    with torch.no_grad():
        model.B.normal_(0, 0.08, generator=gen)
        native = base.lm_head(hidden)
        expected = model(hidden, native[:, tokens])
        model.export(folder, "gpt-oss", head)
        saved = export.recover(folder, model, head)
        torch.testing.assert_close(expected, saved(hidden, native[:, tokens]))
        actual = (
            peft.PeftModel.from_pretrained(base, str(folder), local_files_only=True)
            .eval()
            .get_base_model()
            .lm_head(hidden)
        )
        torch.testing.assert_close(actual[:, tokens], expected)
        mask = torch.ones(113, dtype=torch.bool)
        mask[tokens] = False
        assert torch.equal(native[:, mask], actual[:, mask])
    path = folder / "adapter_model.safetensors"
    data = load_file(path)
    data["base_model.model.lm_head.lora_B.weight"][mask] = 1.0
    save_file(data, path)
    with pytest.raises(ValueError, match="outside"):
        export.recover(folder, model, head)
