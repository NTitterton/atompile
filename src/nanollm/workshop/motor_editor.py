"""One motor observation, a single causal reply and paired fine simulations."""

from __future__ import annotations

from pathlib import Path

from nanollm.rival import program

from . import assess, head
from . import motor_game as g
from . import motor_publication as publication
from . import transformers_policy as hf


def observe(pool, build, stress):
    mode = g.mode("search")
    measurements = g.measure(pool, [build], [stress], mode)
    rows = g.verify(measurements, [build], [stress], mode, contacts=True)[0]
    return dict(
        opening=build.program,
        installation=stress.vector,
        diagnosis=g.diagnosis(rows),
        prompt=g.describe(build, stress, rows),
        observations=measurements[0],
    )


def design(pool, build, stress, observed, respond):
    prompt = observed["prompt"]
    answer = respond(prompt)
    (move,) = assess.verify_greedy(publication.single(prompt, answer), [prompt], ["motor"])
    return evaluate(pool, build, stress, observed, move, prediction=answer)


def evaluate(pool, build, stress, observed, move, *, prediction=None):
    manual = prediction is None
    changed = move.apply(build)
    options = [build] if changed == build else [build, changed]
    tests = g.measure(pool, options, [stress] * len(options), g.mode("test"))
    data = dict(
        **observed,
        **(dict(manual_edit=str(move)) if manual else dict(prediction=prediction)),
        proposed=changed.program,
        test=dict(opening=tests[0], motor=tests[-1]),
    )
    return data, publication.check_response(data, contacts=True, manual=manual)


def reply(batch):
    """Reduce exactly one 120B decision to the shared JSON format."""
    (code,) = batch["codes"]
    (table,) = batch["probabilities"]
    (length,) = batch["tokens"]
    program.Edit.parse(code)
    return dict(code=code, tokens=length, probabilities=table)


class MotorPolicy:
    """Apply the published PEFT tensors to an already loaded Transformers model."""

    def __init__(self, model, tokenizer, folder, *, sha256):
        from peft import PeftModel

        if isinstance(model, PeftModel) or getattr(model, "peft_config", None):
            raise ValueError("Use a fresh base model")
        folder = Path(folder)
        receipt, info, _ = publication.check_bundle(folder, sha256)
        config = model.config
        expected = dict(
            model_type="gpt_oss",
            num_hidden_layers=info["layer"] + 1,
            hidden_size=info["width"],
            vocab_size=info["vocab"],
            num_local_experts=128,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=64,
            tie_word_embeddings=False,
        )
        if any(getattr(config, k, None) != v for k, v in expected.items()) or getattr(
            config, "_commit_hash", None
        ) not in (None, info["revision"]):
            raise ValueError("Use the pinned GPT-OSS-120B base")
        self.grammar = info["grammar"]
        digits = "".join(f"{i:03}" for i in range(head.WORDS))
        if tokenizer.encode(digits, add_special_tokens=False) != self.grammar["token_ids"]:
            raise ValueError("Use the training tokenizer")
        self.tokenizer = tokenizer
        self.sha256 = receipt["sha256"]
        self.model = PeftModel.from_pretrained(
            model, str(folder.resolve()), local_files_only=True, is_trainable=False
        ).eval()

    def reply(self, prompt):
        ids = hf.prefix(self.tokenizer, self.grammar, prompt)
        code, probs = hf.predict(self.model, ids, self.grammar["token_ids"])
        result = dict(code=code, probabilities=probs, tokens=len(ids))
        assess.verify_greedy(publication.single(prompt, result), [prompt], ["motor"])
        return result

    def repair(self, pool, build, stress):
        """Return the decision, original readings, final trajectories and verified scores."""
        opening = observe(pool, build, stress)
        return design(pool, build, stress, opening, self.reply)
