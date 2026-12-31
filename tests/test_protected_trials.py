"""Check grouping, all orientations and separation between initial and trial passes."""

import numpy as np
import pytest

from nanollm.workshop import protected_trials as t

s = t.s
p = s.p


def test_four_substitutions_at_any_rotation():
    # Compare the inexpensive two-bit test against a direct count.
    rng = np.random.default_rng(312)
    for _ in range(16):
        a = s.screen.name(int(rng.integers(2**32)))
        words = [a[k:] + a[:k] for k in range(16)]
        rotations = np.array(s.game.spins(a), dtype=np.uint32)
        for h in range(17):
            b = list(words[int(rng.integers(16))])
            for i in rng.choice(16, size=h, replace=False):
                b[i] = str((int(b[i]) + 1) % 4)
            b = "".join(b)
            expected = any(sum(x != y for x, y in zip(v, b, strict=True)) <= 4 for v in words)
            assert s.conflict(rotations, s.screen.number(b)) == expected
    assert not s.conflict(np.array([], dtype=np.uint32), 0)
    for bad in (None, -1, True, 2**32):
        with pytest.raises(ValueError):
            s.conflict(np.zeros(16, dtype=np.uint32), bad)
    with pytest.raises(ValueError):
        s.conflict(np.zeros(15, dtype=np.uint32), 1)


def test_separate_orbits():
    word = "0012330303000022"
    rotated = word[1:] + word[:1]
    earlier = np.zeros(16, dtype=np.uint32)
    empty = p.previous.Exclusions(frozenset(), frozenset())
    assert s.validate([word], empty, earlier) == 49
    assert s.validate(["3" * 16], empty, earlier) == 4
    for other in (word, rotated, "0" * 16, "3203" + "0" * 12, *s.game.edits(rotated)[1:4]):
        with pytest.raises(ValueError):
            s.validate([word, other], empty, earlier)
    deny = p.previous.Exclusions(frozenset(), frozenset(s.game.spins(s.game.edits(word)[4])))
    with pytest.raises(ValueError):
        s.validate([word], deny, earlier)


def test_batches_reports_and_order():
    words = [s.screen.name(i) for i in range(s.DRAWS)]
    panel = {"drafts": words}
    assert s.jobs(panel, "initial", 4) == words[64:80]
    assert s.jobs(panel, "alternatives", 0)[:48] == s.game.edits(words[0])[1:]
    assert len(s.BLOCKS) == 128
    for wrong in (False, -1, 128, "1"):
        with pytest.raises(ValueError):
            s.index(wrong)
    groups = [
        [[words[i], s.screen.Outcome(i, 0, "a" * 64).pack()] for i in s.index(j)] for j in s.BLOCKS
    ]
    actual = s.rows(panel, "initial", groups)
    assert len(actual) == s.DRAWS
    swapped = s.prompts(panel, actual, True)
    for i in (0, 1, 2047):
        assert swapped[i] == s.game.prompt(words[i], actual[(i + 1) % s.DRAWS][0])
    with pytest.raises(ValueError):
        s.rows(panel, "alternatives", groups)
    groups[-1][-1][0] = words[3]
    with pytest.raises(ValueError):
        s.rows(panel, "initial", groups)


def test_require_committed_ballot(tmp_path):
    assert p.settings()["options"] == 48
    for split, picks in (("initial", "none"), ("alternatives", None), ("test", None)):
        with pytest.raises(ValueError):
            t.identity(split, "x", picks)
    (tmp_path / "initial").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        t.path(tmp_path, "initial", "repeat", 0)
    with pytest.raises(ValueError):
        t.path(tmp_path, "alternatives", "verify", 0)


@pytest.mark.skipif(not p.PLAN.is_file(), reason="Awaiting new drafts")
def test_plan():
    panel = t.locked(t.digest(p.PLAN))
    assert panel["drawings"] == 100352
    assert len(set(panel["drafts"])) == 2048
    assert len({name for w in panel["drafts"] for name in s.game.edits(w)}) == 100352
    assert panel["rotations"] <= 100352


@pytest.mark.parametrize("split", ["initial", "alternatives"])
def test_report(split):
    if not s.OUT[split].exists():
        pytest.skip("Measure this split first")
    picks = t.digest(s.PICKS) if split == "alternatives" else None
    _, doc, rows = t.archive(split, t.digest(s.PLAN), picks, "check")
    assert len(rows) == 2048
    assert doc["measurements"] == doc["repeats"] == 2048 * (1 if not picks else 48) * 128
