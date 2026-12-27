"""Run an exported repair policy on an already loaded Transformers GPT-OSS model.

This is a single-request inference path for a machine that can hold the base
model. No model server, generation configuration or custom CUDA kernels here.
"""

from __future__ import annotations

from pathlib import Path

import torch

from nanollm.gears.tournament import fingerprint
from nanollm.rival import bench, command, session

from . import adapter, assess, credit_publication, head, publication, reset_publication, study

BUNDLES = {
    **dict.fromkeys(adapter.PATHS, publication),
    **dict.fromkeys(credit_publication.PATHS, credit_publication),
    **dict.fromkeys(reset_publication.PATHS, reset_publication),
}


def prefix(tokenizer, grammar, prompt):
    """Use the exact training template, including the assistant's channel tag."""
    if not isinstance(prompt, str) or not prompt or "<|" in prompt or "|>" in prompt:
        raise ValueError("Expected plain simulator output")
    text = grammar["template"].format(prompt=prompt)
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not 0 < len(tokens) <= study.settings()["examples"]["length_limit"] - 5:
        raise ValueError("Prompt outside the trained length range")
    return tokens


@torch.inference_mode()
def predict(model, tokens, numbers):
    """Cache only this prompt and its own answers. Restrict each conditional."""
    if model.training:
        raise ValueError("Use an evaluation model")
    device = model.get_input_embeddings().weight.device
    current = torch.tensor([tokens], device=device, dtype=torch.long)
    index = torch.tensor(numbers, dtype=torch.long)
    legal = head.field_mask("cpu")
    if index.shape != (head.WORDS,) or len(set(numbers)) != head.WORDS:
        raise ValueError("Expected one token per number")
    rows, generated = [], []
    cache = None
    for allowed in legal:
        prediction = model(
            input_ids=current,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        cache = prediction.cache
        if cache is None or prediction.logits.shape[:2] != (1, 1):
            raise ValueError("Expected cached next-token logits")
        raw = prediction.logits[0, 0]
        logits = raw.index_select(0, index.to(raw.device)).float().cpu()
        probs = torch.softmax(logits.masked_fill(~allowed, -torch.inf), dim=0)
        if not torch.isfinite(probs).all():
            raise ValueError("Non-finite allowed logits")
        choice = int(probs.argmax())
        rows.append(probs.tolist())
        generated.append(choice)
        current = index[choice].to(device).reshape(1, 1)
    return "".join(f"{v:03}" for v in generated), rows


class RepairPolicy:
    """Attach one adapter to an unmodified base. Never stack competing policies."""

    def __init__(self, model, tokenizer, folder, *, sha256, policy="league"):
        from peft import PeftModel

        if (
            policy not in BUNDLES
            or isinstance(model, PeftModel)
            or getattr(model, "peft_config", None)
        ):
            raise ValueError("Select a repair policy and a fresh base model")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError("Supply the model manifest digest")
        folder = Path(folder)
        package = BUNDLES[policy]
        receipt, info, _ = package.check_bundle(folder, sha256)
        config = model.config
        if (
            config.model_type != "gpt_oss"
            or config.num_hidden_layers != info["layer"] + 1
            or config.hidden_size != info["width"]
            or config.vocab_size != info["vocab"]
            or config.num_local_experts != 128
            or config.num_attention_heads != 64
            or config.num_key_value_heads != 8
            or config.head_dim != 64
            or config.tie_word_embeddings
            or getattr(config, "_commit_hash", None) not in (None, info["revision"])
        ):
            raise ValueError("Expected the pinned GPT-OSS-120B architecture")
        self.grammar = info["grammar"]
        digits = "".join(f"{i:03}" for i in range(head.WORDS))
        if tokenizer.encode(digits, add_special_tokens=False) != self.grammar["token_ids"]:
            raise ValueError("Tokenizer does not match the number tokens")
        self.tokenizer = tokenizer
        self.sha256 = receipt["sha256"]
        self.policy = policy
        self.model = PeftModel.from_pretrained(
            model,
            str((folder / info["paths"][policy]).resolve()),
            local_files_only=True,
            is_trainable=False,
        ).eval()

    def reply(self, prompt):
        """Return an 18-digit edit and its full masked probability table."""
        tokens = prefix(self.tokenizer, self.grammar, prompt)
        code, table = predict(self.model, tokens, self.grammar["token_ids"])
        result = dict(
            conditioning=fingerprint(dict(prompts=[prompt], policies=[self.policy])),
            codes=[code],
            probabilities=[table],
            tokens=[len(tokens)],
        )
        assess.verify_greedy(result, [prompt], [self.policy])
        return result

    def design(self, request, dest, *, workers=2, refine=True, on_repeat=None):
        """Measure, edit twice and export the winner in the CPU replay format."""
        dest = Path(dest)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Choose a new destination")
        if type(workers) is not int or workers not in range(1, 5):
            raise ValueError("Use one to four simulator threads")
        build, stress = bench.request(command.read(Path(request)))
        aim = command.target(on_repeat)
        run_log = []
        with bench.simulator(workers) as measure:
            history = bench.experiment(measure, build, stress, [])
            for _ in range(session.LIMIT):
                prompt = history.observation()
                result = self.reply(prompt)
                run_log.append(dict(prompt=prompt, reply=result))
                command.submit(history, result["codes"][0], measure, aim, run_log[-1])
            check = bench.check_winner(history, measure) if refine else None
        source = dict(
            kind="live",
            engine="transformers",
            model=self.sha256,
            policy=self.policy,
            predictions=run_log,
        )
        return bench.write(dest, history, check=check, source=source)
