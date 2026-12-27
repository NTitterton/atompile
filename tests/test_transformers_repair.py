"""Test decoding mechanics with a small untrained Transformers fixture on CPU."""

from types import SimpleNamespace

import pytest
import torch

from nanollm.rival import program
from nanollm.workshop import head
from nanollm.workshop import transformers_policy as hf

pytest.importorskip("peft")
pytest.importorskip("transformers")


def fixture():
    from peft import LoraConfig, get_peft_model
    from transformers import GptOssConfig, GptOssForCausalLM

    settings = GptOssConfig(
        num_hidden_layers=2,
        num_local_experts=3,
        num_experts_per_tok=2,
        vocab_size=132,
        hidden_size=32,
        intermediate_size=32,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=8,
        pad_token_id=131,
        bos_token_id=129,
        eos_token_id=130,
        layer_types=["sliding_attention", "full_attention"],
        attn_implementation="eager",
        experts_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5931)
        base = GptOssForCausalLM(settings)
        policy = get_peft_model(
            base,
            LoraConfig(
                r=2,
                lora_alpha=4,
                task_type="CAUSAL_LM",
                target_modules=["model.layers.1.self_attn." + side + "_proj" for side in "qkvo"]
                + ["lm_head"],
            ),
        ).eval()
        for name, p in policy.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(p, std=0.03)
        return policy


@torch.inference_mode()
def test_cached_six_fields_match_fresh_full_context():
    model = fixture()
    numbers = list(range(90, 29, -1))
    prefix = [1, 3, 4, 9, 8, 3, 5, 2, 9, 12, 4, 2, 23, 7, 8, 1, 2]
    code, rows = hf.predict(model, prefix, numbers)
    columns = program.Edit.parse(code).values
    full = prefix + [numbers[v] for v in columns]
    logits = (
        model(input_ids=torch.tensor([full[:-1]]), use_cache=False).logits[0, -6:, numbers].float()
    )
    want = torch.softmax(logits.masked_fill(~head.field_mask("cpu"), -torch.inf), dim=1)
    torch.testing.assert_close(torch.tensor(rows), want, atol=2e-6, rtol=1e-5)
    assert list(columns) == want.argmax(-1).tolist()
    assert hf.predict(model, prefix, numbers)[0] == code
    with pytest.raises(ValueError, match="fresh base"):
        hf.RepairPolicy(model, None, ".", sha256="0" * 64)


def test_template_and_field_limits():
    grammar = {"template": "assistant {prompt}"}

    def encode(text, *, add_special_tokens):
        assert text.startswith("assistant ")
        assert not add_special_tokens
        return list(text.encode())

    tokenizer = SimpleNamespace(encode=encode)
    assert bytes(hf.prefix(tokenizer, grammar, "A{B}")) == b"assistant A{B}"
    for bad in ("", "<|start|>", "x|>", "t" * 961):
        with pytest.raises(ValueError):
            hf.prefix(tokenizer, grammar, bad)


def test_backends_must_return_real_scores():
    model = fixture()
    ids = list(range(61))
    with pytest.raises(ValueError, match="number"):
        hf.predict(model, [13, 7], [0] * 61)
    with pytest.raises(ValueError, match="evaluation"):
        hf.predict(model.train(), [13, 7], ids)
    model.eval()
    with torch.no_grad():
        model.get_output_embeddings().weight.fill_(torch.nan)
    with pytest.raises(ValueError, match="finite"):
        hf.predict(model, [13, 7], ids)


def test_peft_roundtrip_in_native_120b_architecture(monkeypatch, tmp_path):
    from pathlib import Path

    from test_repair_release import TOKENS, inputs
    from transformers import GptOssConfig

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import hf_probe

    root, info, _ = inputs(tmp_path)
    tok = SimpleNamespace(encode=lambda *args, **kwargs: TOKENS)
    pin = "a" * 64

    def fixture_bundle(folder, sha):
        assert folder == root and sha == pin
        return {"sha256": pin}, info, {}

    monkeypatch.setattr(hf.publication, "check_bundle", fixture_bundle)
    config = GptOssConfig()
    for policy, sub in info["paths"].items():
        model = hf_probe.skeleton(config)
        assert model.get_input_embeddings().weight.is_meta
        agent = hf.RepairPolicy(model, tok, root, sha256=pin, policy=policy)
        checked = hf_probe.compare(agent.model, root / sub)
        assert len(checked) == 10
        assert checked["base_model.model.lm_head.lora_B.weight"] == [201088, 64]
        del model, agent
    model = hf_probe.skeleton(config)
    config._commit_hash = "1" * 40
    with pytest.raises(ValueError, match="pinned"):
        hf.RepairPolicy(model, tok, root, sha256=pin)


@pytest.mark.parametrize("name", ("league", "gain", "random", "preference", "reset"))
def test_repair_log_can_be_replayed(monkeypatch, tmp_path, name):
    import json
    from contextlib import nullcontext
    from pathlib import Path

    from test_repair_release import abort

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import replay

    policy = object.__new__(hf.RepairPolicy)
    policy.model = fixture()
    policy.policy = name
    policy.sha256 = "1" * 64
    policy.tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1, 3, 4, 7, 2, 3, 9, 11])
    policy.grammar = dict(template="problem {prompt}", token_ids=list(range(61)))

    def measure(*args):
        return [abort() for _ in range(4)]

    monkeypatch.setattr(hf.bench, "simulator", lambda n: nullcontext(measure))
    out = tmp_path / "try"
    request = Path("examples/briefs/repair.json")
    report = policy.design(request, out)
    assert report["model"]["engine"] == "transformers"
    history, source = replay.check(
        json.loads((out / "session.json").read_text()), report, policy.sha256
    )
    assert history.finished and source["policy"] == policy.policy
    assert report["refinement"]["candidate"] == history.choice == 0
    with pytest.raises(FileExistsError):
        policy.design(request, out)
