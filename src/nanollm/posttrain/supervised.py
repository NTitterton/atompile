"""Prepare completion-only causal LM labels for either original checkpoint tokenizer."""

from __future__ import annotations

import json
from pathlib import Path

from atompile.fetch import digest

from .text import MODELS, Encoding


class CompletionEncoder:
    """A batched Dataset.map callable. Labels are unshifted. No example is truncated."""

    def __init__(self, name="gpt-oss", *, root=Path(".local/checkpoints"), max_length=None):
        if name not in MODELS or max_length is not None and max_length < 1:
            raise ValueError("Unknown model or invalid context length")
        config = json.loads(Path("configs/models.json").read_bytes())[name]
        path = Path(root) / name / config["revision"] / "tokenizer.json"
        self.sha256 = digest(path)
        if "sha256:" + self.sha256 != config["files"]["tokenizer.json"]["checksum"]:
            raise ValueError("Different tokenizer bytes")
        self.codec = Encoding(name, Path(root))
        self.codec.tokenizer.no_padding()
        self.codec.tokenizer.no_truncation()
        self.max_length = max_length
        self.suffixes = {}

    @staticmethod
    def message(turns, role):
        if len(turns) != 1 or turns[0]["role"] != role:
            raise ValueError("One user message and one assistant completion required")
        text = turns[0]["content"]
        if not isinstance(text, str) or not text.strip() or "<|" in text or "|>" in text:
            raise ValueError("Unexpected control token or empty text")
        return text

    def sequences(self, batch):
        """Emit (IDs, first completion index) including one final stop token."""
        prompts = [self.codec.render(self.message(q, "user")) for q in batch["prompt"]]
        answers = [self.message(a, "assistant") for a in batch["completion"]]
        if len(answers) != len(prompts):
            raise ValueError("Unequal batch lengths")
        tok = self.codec.tokenizer
        encoded = tok.encode_batch_fast(
            [q + a for q, a in zip(prompts, answers, strict=True)], add_special_tokens=False
        )
        for tokens, answer in zip(encoded, answers, strict=True):
            if answer not in self.suffixes:
                suffix = self.codec.encode(answer)
                if not suffix or tok.decode(suffix, skip_special_tokens=False) != answer:
                    raise ValueError("Lossy answer encoding")
                self.suffixes[answer] = suffix
            suffix = self.suffixes[answer]
            ids = tokens.ids
            first = len(ids) - len(suffix)
            if first < 1 or ids[first:] != suffix:
                raise ValueError("Tokenizer merged prompt and answer")
            ids.append(self.codec.end)
            if self.max_length is not None and len(ids) > self.max_length:
                raise ValueError(f"Need {len(ids)} tokens to preserve the completion")
            yield ids, first

    def __call__(self, batch):
        result = dict(input_ids=[], labels=[], attention_mask=[])
        for ids, start in self.sequences(batch):
            result["input_ids"].append(ids)
            result["labels"].append([-100] * start + ids[start:])
            result["attention_mask"].append([1] * len(ids))
        return result


class PreferenceEncoder(CompletionEncoder):
    """Tokenize both branches and require a shared prefix with distinct complete answers."""

    def __call__(self, batch):
        shared = batch["prompt"]
        result = dict(prompt_ids=[], chosen_ids=[], rejected_ids=[])
        pairs = [
            self.sequences(dict(prompt=shared, completion=batch[k])) for k in ("chosen", "rejected")
        ]
        for (a, i), (b, j) in zip(*pairs, strict=True):
            if a[:i] != b[:j] or a[i:] == b[j:]:
                raise ValueError("Expected different completions with the same prompt")
            result["prompt_ids"].append(a[:i])
            result["chosen_ids"].append(a[i:])
            result["rejected_ids"].append(b[j:])
        return result
