"""Prompt privacy, causal alignment and bounded serialization for Open Exchange."""

import gzip
from collections import Counter
from copy import deepcopy

import pytest
import torch

from nanollm.workshop import exchange_prefix as e


class Codec:
    pad = 2048

    def render(self, s):
        return f"{{{s}}}"

    def encode(self, s):
        return [ord(x) for x in s]

    def single(self, s):
        return ord(s)


def diagram():
    parent = "7" * 64
    order = [
        [-1, [0, 1], 359, 275, -26, 1],
        [-1, [0, 2], 1, 275, -26, 1],
        [1, [5, 6], 120, 191, 22, 7],
    ]
    chains = sorted(order, key=lambda c: e.api.order(parent, c[0], c[1]))
    a, b, c = [chains.index(x) for x in order]
    return dict(id="parent", parent=parent, chains=chains, pairs=[[a, c], [b, c]], screen="B++")


def test_chain_and_collisions():
    row = diagram()
    instruction, suffix = e.prompt.prompt(row)
    assert "parent" not in instruction and row["parent"] not in suffix
    assert suffix.count(" -000275474032?") == 2 and " +024191522096?" in suffix
    assert e.prompt.collisions(row) == (1, 1)
    altered = deepcopy(row)
    altered.update(id="another", screen="DE++")
    assert e.prompt.prompt(altered) == e.prompt.prompt(row)
    with pytest.raises(ValueError):
        e.prompt.markers(row, "reverse-pairs")


@pytest.mark.parametrize("order", ["original", "reverse"])
def test_no_earlier_answers(order):
    row = diagram()
    codec = Codec()
    x = e.tokenize([row], order, codec, full=True)
    y = e.tokenize([row], order, codec)
    assert torch.equal(x.ids, y.ids)
    assert torch.equal(x.lengths, y.lengths)
    assert x.description == y.description
    assert x.description["duplicate_endpoints"] == x.description["duplicate_descriptions"] == 1
    assert x.lengths.shape == (1, 192) and x.ids.shape == (1, 1280)
    assert x.lengths[0, 3:-1].eq(0).all()
    s = codec.render(e.prompt.INSTRUCTION)
    codes = e.prompt.markers(row, order)
    for j, marker in zip([0, 1, 2, 191], codes, strict=True):
        s += marker
        assert int(x.lengths[0, j]) == len(s) - 1
        assert x.ids[0, : len(s)].tolist() == codec.encode(s)
    assert x.ids[0, len(s) :].eq(codec.pad).all()
    assert e.settings()["seeds"] == list(e.game.SEEDS)


def test_ambiguity_and_limits():
    row = diagram()
    for invalid in ([], [row, row], [dict(row, screen="D", chains=[], pairs=[])]):
        with pytest.raises(ValueError):
            e.tokenize(invalid, "original", Codec())
    changed = Codec()
    changed.single = lambda s: 3
    with pytest.raises(ValueError, match="vocabulary"):
        e.tokenize([row], "original", changed)
    changed = Codec()
    changed.render = lambda s: "x" * 1280
    with pytest.raises(ValueError, match="width"):
        e.tokenize([row], "original", changed)
    changed = Codec()
    changed.encode = lambda s: list(map(ord, s)) + [1] * int(s.endswith("?B") and s.startswith("{"))
    with pytest.raises(ValueError, match="boundary"):
        e.tokenize([row], "original", changed, full=True)


def test_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "WIDTH", 10)
    monkeypatch.setattr(e, "DEPTH", 3)
    x = torch.ones((2, 10, 3), dtype=torch.bfloat16)
    plan = dict(source=e.sources(), mode="train", tokens=dict(rows=2))
    note = dict(
        plan=plan,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sha256=e.common.raw_digest(x),
    )
    path = tmp_path / "prefix.safetensors"
    e.save({"hidden": x}, path)
    e.atomic_json(tmp_path / "prefix.json", dict(run=note, sha256=e.digest(path)))
    table, saved = e.read(tmp_path, plan)
    assert torch.equal(table, x) and saved == note
    with pytest.raises(ValueError):
        e.read(tmp_path, dict(plan, mode="original"))
    with pytest.raises(ValueError):
        e.validate(x.float(), 2)
    x[0, 0, 0] = torch.nan
    with pytest.raises(ValueError):
        e.validate(x, 2)
    path.write_bytes(b"")
    with pytest.raises(ValueError):
        e.read(tmp_path, plan)


def test_public_record():
    if not e.RECEIPT.exists():
        pytest.skip("Tokenization pending")
    meta = e.json.loads(e.RECEIPT.read_bytes())
    for key, plan in meta["orders"].items():
        assert plan["mode"] == key and plan["source"] == e.sources()
        assert plan["inventory"] == e.digest(e.g.PLAN)
        assert plan["tokens"]["longest"] <= e.WIDTH and plan["tokens"]["queries"] == 192
        assert plan["microbatch"] == 1 and plan["batch"] == (16 if key == "train" else 1)


def test_public_description_collisions():
    if not e.RECEIPT.exists():
        pytest.skip("Tokenization pending")
    with gzip.open(e.g.INVENTORY) as stream:
        inventory = e.json.load(stream)
    saved = e.json.loads(e.RECEIPT.read_bytes())["orders"]
    for part, key, affected, trades in (
        ("train", "train", 198, 8030),
        ("test", "original", 124, 2727),
    ):
        duplicate = extra = parents = ambiguous = 0
        for row in inventory[part]:
            marks = e.prompt.markers(row, "original")[:-1]
            options = Counter((marks[a], marks[b]) for a, b in row["pairs"])
            duplicate += len(marks) - len(set(marks))
            extra += len(row["pairs"]) - len(options)
            parents += len(options) != len(row["pairs"])
            ambiguous += sum(n for n in options.values() if n > 1)
            assert max(options.values()) <= 3
        assert (duplicate, extra) == tuple(
            saved[key]["tokens"][k] for k in ["duplicate_endpoints", "duplicate_descriptions"]
        )
        assert (parents, ambiguous) == (affected, trades)
