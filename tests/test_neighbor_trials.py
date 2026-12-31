"""Test group isolation, outcome accounting and the order of the prospective comparison."""

import json

import pytest

from nanollm.workshop import neighbor_trials as t

s = t.s


def test_seals_and_invalid_blocks(tmp_path):
    for block in (-1, 64, True, 1.0):
        with pytest.raises(ValueError):
            t.path(tmp_path, "initial", "measure", block)
    for inputs in (
        ("alternatives", "1" * 64, None),
        ("initial", "1" * 64, "2" * 64),
        ("wrong", None, None),
    ):
        with pytest.raises(ValueError):
            t.identity(*inputs)
    assert s.index(0)[0] == 0 and s.index(63)[-1] == 511
    with pytest.raises(ValueError):
        t.path(tmp_path, "initial", "validation", 0)
    (tmp_path / "initial").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        t.path(tmp_path, "initial", "repeat", 0)


def test_prompt_swaps_only_the_report():
    words = [s.screen.name(i) for i in range(s.DRAWS)]
    reports = [[s.screen.Outcome(i + 1, 0, "a" * 64)] for i in range(s.DRAWS)]
    panel = {"drafts": words}
    a, b = (s.prompts(panel, reports, swap) for swap in (False, True))
    assert len(set(a + b)) == 2 * s.DRAWS
    for i in range(s.DRAWS):
        j = (i + 1) % s.DRAWS
        assert b[i] == s.game.prompt(words[i], reports[j][0])
        assert b[i].splitlines()[2] == a[i].splitlines()[2]
        assert b[i].splitlines()[4:12] == a[j].splitlines()[4:12]
    with pytest.raises(ValueError):
        s.prompts(panel, reports[:-1] + [reports[0] * 2])


def test_end_to_end_measurement_blocks(tmp_path):
    panel = {"drafts": [s.screen.name(i) for i in range(s.DRAWS)]}
    record = {"split": "initial"}
    for phase in t.PHASES:
        for i in s.BLOCKS:
            path = t.path(tmp_path, "initial", phase, i)
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                [word, s.screen.Outcome(k, 0, "e" * 64).pack()]
                for k, word in enumerate(s.jobs(panel, "initial", i))
            ]
            path.write_bytes(t.encode(dict(run=record, block=i, readings=rows)))
    groups = t.collect(tmp_path, "initial", record)
    report, rows = t.summary(panel, record, groups)
    assert report["initial"] == 64 * 12
    assert report["drawings"] == len(rows) == s.DRAWS
    assert report["measurements"] == report["repeats"] == 65536
    assert report["prompts"]["observed"] != report["prompts"]["swapped"]
    assert all(len(r) == 1 for r in rows)
    path.write_bytes(b"{}")
    with pytest.raises(ValueError):
        t.collect(tmp_path, "initial", record)
    with pytest.raises(ValueError):
        s.rows(panel, "alternatives", groups)
    groups[5][1] = groups[5][0]
    with pytest.raises(ValueError):
        s.rows(panel, "initial", groups)


def test_panel_is_rotation_disjoint():
    if not s.PLAN.exists():
        pytest.skip("Publish the drawing list first")
    plan = t.locked(t.digest(s.PLAN))
    # Independent test using strings. If an edit of two parents can coincide
    # under rotation, their radius-one neighborhoods will intersect.
    earlier = t.search.raw(t.search.TAPE, t.search.LIMIT)
    old = json.loads(s.OLD.read_bytes())
    history = (
        [w for row in earlier[: s.screen.ROUNDS + 1] for w, _ in row] + old["train"] + old["test"]
    )
    assert len(history) == plan["population"] == 7296

    def canonical(w):
        return min(w[j:] + w[:j] for j in range(16))

    seen = {canonical(v) for w in history for v in s.game.edits(w)}
    blocked = t.search.previous.excluded()
    for i, w in enumerate(plan["drafts"]):
        variants = s.game.edits(w)
        unique = set(map(canonical, variants))
        assert not seen.intersection(unique)
        assert not any(s.screen.number(v) in blocked for v in variants)
        seen.update(unique)
        block, j = divmod(i, s.SIZE)
        assert s.jobs(plan, "initial", block)[j] == w
        assert s.jobs(plan, "alternatives", block)[j * 48 : (j + 1) * 48] == variants[1:]


@pytest.mark.parametrize("name", s.OUT)
def test_measurements(name):
    if not s.OUT[name].exists():
        pytest.skip("Awaiting published reports")
    picks = None if name == "initial" else t.digest(s.PICKS)
    panel, doc, rows = t.archive(name, t.digest(s.PLAN), picks, "check")
    assert len(rows) == 512
    assert set(map(len, rows)) == ({1} if name == "initial" else {48})
    assert doc["drawings"] == (512 if name == "initial" else 24576)
    assert len(panel["drafts"]) == s.DRAWS
