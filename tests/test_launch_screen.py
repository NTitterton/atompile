"""Check that the input records omit all new alternative launches."""

import json

import pytest

from nanollm.workshop import launch_screen as s


def test_disjoint_blocks(tmp_path):
    assert s.WIDTH == 8
    assert sum(len(s.game.trials("inputs", i)) for i in range(656)) == 25232
    assert sum(len(s.game.trials("answers", i)) for i in range(512, 656)) == 6912
    assert set(s.blocks("inputs")) == set(range(82))
    assert set(s.blocks("answers")) == set(range(64, 82))
    for k in (-1, 63, True, 82):
        with pytest.raises(ValueError):
            s.path(tmp_path, "answers", "measure", k)
    with pytest.raises(ValueError):
        s.identity("answers", "a" * 64, None)
    with pytest.raises(ValueError):
        s.identity("inputs", "a" * 64, "b" * 64)


def test_new_inputs_do_not_contain_repairs():
    if not s.PLAN.exists():
        pytest.skip("Need split")
    cfg = s.settings()
    panel = json.loads(s.PLAN.read_bytes())
    assert panel["process"] == s.digest(s.Path(s.game.__file__))
    assert s.digest(s.RULE) == s.PIN
    assert panel["example"] == cfg["example"]
    seen = set()
    for i in range(656):
        w = s.game.draft(panel, i)
        words = s.game.edits(w)
        if i < 640:
            assert not any(k in seen for k in words)
            seen.update(k[j:] + k[:j] for k in words for j in range(16))
        if i >= 512:
            assert len(s.jobs(panel, "inputs", i // 8)) == 8
            assert w == s.jobs(panel, "inputs", i // 8)[i % 8]
            assert words[1:] == s.jobs(panel, "answers", i // 8)[48 * (i % 8) : 48 * (i % 8 + 1)]
    assert len(s.jobs(panel, "inputs", 63)) == 392


def test_changed_block():
    row = ["0" * 16, s.rules.Outcome(1, 1, "4" * 64).pack()]
    assert s.read_sets([row[0]], [row])[0].passed == 1
    with pytest.raises(ValueError):
        s.read_sets(["1" * 16], [row])
    with pytest.raises(ValueError):
        s.read_sets([], [row])


def test_generated_input():
    target = s.OUT["inputs"]
    if not target.exists() or not s.search.m.f.parts.REFERENCE.exists():
        pytest.skip("Awaiting measured training data")
    plan, report, cases = s.archive("inputs", s.digest(s.PLAN), None, "check")
    assert report["measurements"] == report["repeats"] == 3229696
    assert len(cases) == 656 and all(len(cases[i]) == (49 if i < 512 else 1) for i in cases)
    assert plan["train"][0] != plan["test"][0]
