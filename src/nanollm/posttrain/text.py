"""Native direct-completion prompts. The entire legal action set uses single tokens."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

MODELS = ("inkling", "gpt-oss")
SYSTEM = (
    "You are ChatGPT, a large language model trained by OpenAI.\n"
    "Knowledge cutoff: 2024-06\nCurrent date: 2026-12-19\n\nReasoning: low\n\n"
    "# Valid channels: analysis, commentary, final. Channel must be included for every message."
)


class Encoding:
    def __init__(self, name, root=Path(".local/checkpoints")):
        spec = json.loads(Path("configs/models.json").read_text())[name]
        self.name = name
        self.revision = spec["revision"]
        self.tokenizer = Tokenizer.from_file(str(root / name / self.revision / "tokenizer.json"))
        self._ids = {}
        self.end = self.single("<|endoftext|>" if name == "inkling" else "<|return|>")
        self.pad = 199998 if name == "inkling" else 199999

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def single(self, action):
        if action in self._ids:
            return self._ids[action]
        ids = self.encode(action)
        if len(ids) != 1 or self.tokenizer.decode(ids, skip_special_tokens=False) != action:
            raise ValueError(f"Not a single token for {self.name}: {action!r}")
        self._ids[action] = ids[0]
        return ids[0]

    def render(self, prompt):
        if "<|" in prompt or "|>" in prompt:
            raise ValueError("No control token in user input")
        if self.name == "inkling":
            return "<|endoftext|>Problem\n" + prompt + "\nAnswer\n"
        if self.name == "gpt-oss":
            return (
                "<|start|>system<|message|>" + SYSTEM + "<|end|>"
                "<|start|>user<|message|>" + prompt + "<|end|>"
                "<|start|>assistant<|channel|>final<|message|>"
            )
        raise ValueError(self.name)

    def prompt(self, prompt):
        return self.encode(self.render(prompt))

    def supervision(self, example):
        prefix = self.prompt(example.prompt)
        answer = self.single(example.answer)
        complete = prefix + [answer, self.end]
        # Target i is next token i+1. Only the answer and terminator carry weight.
        return complete[:-1], complete[1:], [0.0] * (len(prefix) - 1) + [1.0, 1.0]
