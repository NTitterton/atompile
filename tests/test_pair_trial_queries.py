"""A trial is an indivisible code at a single prefix marker."""

import importlib
import re

import pytest

pytest.importorskip("torch")

q = importlib.import_module("nanollm.workshop.pair_trial_queries")


class Codec:
    def single(self, token):
        return int(token) + 100

    def encode(self, text):
        return [self.single(v) if v.isdigit() else ord(v) for v in re.findall(r"\d+|.", text)]


def test_tester_and_pair_boundaries():
    codec = Codec()
    actual = q.vocabulary(codec)
    assert actual == list(range(110, 137)) + list(range(100, 108))

    class Broken(Codec):
        def encode(self, text):
            if text.endswith(" 08=35"):
                return super().encode(text[:-1])
            return super().encode(text)

    with pytest.raises(ValueError, match="Ambiguous"):
        q.vocabulary(Broken())


def test_prompt_contains_only_released_observations():
    rows = q.prompts("train")
    test = q.prompts("test")
    assert len(set(rows)) == 1024 and len(set(test)) == 480
    assert not set(rows).intersection(test)
    for text in [rows[0], test[0]]:
        report = text.splitlines()[-2].split()
        assert len(report) == 16
        assert all(
            re.fullmatch(r"[0123]{3}/(1\d|2\d|3[0-6])[+-]\d{1,3}", field) for field in report
        )


def test_published_trial_tokens():
    if not q.TOKENS.exists():
        pytest.skip("Awaiting tokenizer audit")
    plans = q.b.sweep.verify_file(q.TOKENS, q.digest(q.TOKENS))
    for k, n in (("train", 1024), ("test", 480)):
        p = plans[k]
        assert p["protocol"] == q.data.PIN and p["study"] == q.data.source()
        assert p["queries"] == q.digest(q.Path(q.__file__))
        assert p["tokens"]["rows"] == p["tokens"]["unique"] == n
        assert p["tokens"]["prompts"] == q.b.a.stamp(q.prompts(k))
        assert len(set(p["actions"])) == 35
        assert p["tokens"]["longest"] <= 384
