"""Independent checks of masking, history, cyclic separation and the repeating rim."""

import gzip
import itertools
from collections import Counter

import pytest

from atompile import brake_design as d
from atompile.fetch import digest


def test_rules_and_pairs():
    cfg = d.settings()
    assert cfg["panels"]["seed"] == 270101107
    word = "3102200321233103"
    for i, j in itertools.combinations(range(16), 2):
        masked = d.pattern(word, (i, j))
        assert d.holes(masked) == (i, j)
        names = d.choices(masked)
        assert len(set(names)) == 16
        for k, filled in enumerate(names):
            a, b = divmod(k, 4)
            expected = word[:i] + str(a) + word[i + 1 : j] + str(b) + word[j + 1 :]
            assert filled == expected == d.complete(masked, str(a) + str(b))
        assert d.complete(masked, word[i] + word[j]) == word


@pytest.mark.parametrize("pair", [(1, 1), (2, 1), (-1, 0), (0, True), (1, 16), "12", [1, 2]])
def test_ordered_distinct_sites(pair):
    with pytest.raises(ValueError):
        d.pattern(d.REFERENCE, pair)


@pytest.mark.parametrize(
    "bad", ["0" * 16, "Y" + "0" * 14 + "X", "XXY" + "3" * 13, "XY" + "0" * 13 + "4", None, 25]
)
def test_malformed_drawing(bad):
    with pytest.raises(ValueError):
        d.complete(bad, "11")
    with pytest.raises(ValueError):
        d.complete("XY" + "1" * 14, "14")


def test_reserving_any_single_completion_skips_the_whole_family():
    a, b, c, draft = "0000000000000000", "0103023311210111", "3102321333311230", "1030022213023211"
    pair = (2, 12)
    stream = iter([int(v, 4) for v in [a, b, c, draft, draft]])

    class Forced:
        @staticmethod
        def getrandbits(width):
            assert width == 32
            return next(stream)

    old = d.complete(d.pattern(b, pair), "13")
    taken = min(int(old[i:] + old[:i], 4) for i in range(16))
    disallowed = d.complete(d.pattern(c, pair), "02")
    seen = set()
    rejected = Counter()

    def draw():
        return d.propose(Forced(), pair, {taken}, {int(disallowed, 4)}, seen, rejected)

    assert draw() == d.pattern(draft, pair)
    assert len(seen) == 16
    assert rejected == dict(regular=1, balance=1, history=1)
    with pytest.raises(StopIteration):
        draw()
    assert rejected["related"] == 1


def test_inventory_and_rotation_readback():
    old = {0, 1, 2, 3}
    table = d.draw(old, set(), "1" * 64, "a" * 64)
    drafts = table["drafts"]
    assert {k: len(v) for k, v in drafts.items()} == dict(train=1920, test=480, repeat=120)
    assert [table["inventory"][k]["rotations"] for k in ("train", "test")] == [30720, 7680]
    assert table["inventory"]["repeat"]["prior"] == 4
    repeated = d.names(drafts["repeat"], "repeat")
    assert [sum(w.count("0") == k for w in repeated) for k in [16, 15, 14]] == [1, 48, 1080]
    w = d.complete(drafts["test"][0], "30")
    with pytest.raises(ValueError, match="related"):
        d.audit(drafts, {min(int(w[i:] + w[:i], 4) for i in range(16))}, set())
    with pytest.raises(ValueError, match="Unbalanced"):
        d.audit(drafts, old, {int(w, 4)})
    drafts["test"][0] = drafts["test"][1]
    with pytest.raises(ValueError, match="Incomplete"):
        d.audit(drafts, old, set())


def test_bounded_reads(tmp_path):
    note = tmp_path / "data"
    raw = d.encode(["a"] * 2048)
    note.write_bytes(gzip.compress(raw, mtime=0))
    pin = digest(note)
    assert len(d.read(note, pin, len(raw), packed=True)) == 2048
    for bad, limit in [(pin, len(raw) - 1), ("F" * 64, len(raw)), ("0" * 64, len(raw))]:
        with pytest.raises(ValueError):
            d.read(note, bad, limit, packed=True)
    note.write_bytes(b"[1, 2]")
    with pytest.raises(ValueError, match="Noncanonical"):
        d.read(note, digest(note))
