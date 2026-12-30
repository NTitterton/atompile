"""The additional load information must not change any legal answer."""

import importlib
import re

import pytest

torch = pytest.importorskip("torch")
q = importlib.import_module("nanollm.workshop.feedback_queries")


class Codec:
    pad = 0

    def single(self, t):
        return int(t) + 100

    def render(self, t):
        return t

    def encode(self, t):
        return [self.single(v) if v.isdigit() else ord(v) for v in re.findall(r"\d+|.", t)]


def test_reserve_room_at_every_marker():
    codec = Codec()
    actions = q.old.vocabulary(codec)
    count = len(codec.encode("".join(q.g.game.MARKERS)))
    last = "q" * (q.WIDTH - count)
    b = q.tokenize(["short", last], codec, actions, exhaustive=True)
    assert b.ids.shape == (2, 400)
    assert b.lengths.shape == (2, 17)
    assert b.lengths[1, -1] == 399 and b.ids[1, -1] != codec.pad
    assert b.ids[0, -1] == codec.pad
    assert b.description["longest"] == 400
    for inputs in ([last + "q"], [last, last], []):
        with pytest.raises(ValueError):
            q.tokenize(inputs, codec, actions, exhaustive=False)

    class Merged(Codec):
        def encode(self, t):
            seq = super().encode(t)
            return seq[:-1] if t.startswith("q") and t.endswith(" 08=35") else seq

    with pytest.raises(ValueError, match="continuation"):
        q.tokenize([last], Merged(), actions, exhaustive=True)


def test_prefix_must_include_all_tokens():
    hidden = torch.zeros((1, q.WIDTH, 2880), dtype=torch.bfloat16)
    plan = {"tokens": dict(rows=1, width=q.WIDTH, bytes=hidden.nbytes)}
    q.validate(hidden, plan)
    for v in (hidden[:, :384], hidden.float(), hidden + float("inf")):
        with pytest.raises(ValueError, match="frozen prefix"):
            q.validate(v, plan)


def test_load_hint_has_one_input_and_no_other_changes():
    probes = q.grid.prior.feedback("train")
    inputs = q.prompts(q.b.TRAIN, probes, informed=True)
    original = q.old.prompts("train")
    assert len(inputs) == len(set(inputs)) == len(original) == 1024
    for x, y in zip(inputs, original, strict=True):
        lines = x.splitlines()
        cue = lines.pop(2)
        assert re.fullmatch(
            r"Incumbent worst load [0-7], next [0-7], gap \d+ in squared error\.", cue
        )
        assert "\n".join(lines) == y
    if q.TOKENS.is_file():
        note = q.b.sweep.verify_file(q.TOKENS, q.digest(q.TOKENS))
        assert note["tokens"]["prompts"] == q.b.a.stamp(inputs)
        assert note["queries"] == q.digest(q.Path(q.__file__))
        assert note["protocol"] == q.grid.PIN and note["placements"] == q.PLAN
        assert note["original"] == q.ORIGINAL and note["informed"] is True
        assert note["tokens"]["width"] == q.WIDTH
        assert note["tokens"]["longest"] <= q.WIDTH
        assert note["tokens"]["rows"] == 1024
        assert len(set(note["actions"])) == 35
