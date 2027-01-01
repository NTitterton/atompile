"""Check the published drawing interface and the two matched branches."""

import hashlib

import pytest

from atompile import brake_players as p


def test_settings_and_permutations():
    cfg = p.settings()
    assert cfg["model"] == "openai/gpt-oss-120b"
    assert cfg["protocol"] == p.d.PIN
    assert p.hyperparameters(cfg)["designer_live"] == 0.25
    assert p.hyperparameters(cfg)["inspector_live"] == 0.75
    assert p.names() == tuple(reversed(p.names(True)))
    assert len(set(p.names())) == 19
    seen = set()
    for seed in p.SEEDS:
        for stage, n in (("teach", 6), ("game", 4)):
            for e in range(n):
                schedule = p.order(seed, e, stage)
                assert schedule == p.order(seed, e, stage)
                assert len(schedule) == 120 and all(len(b) == 16 for b in schedule)
                assert sorted(sum(schedule, [])) == list(range(1920))
                seen.add(hashlib.sha256(p.d.encode(schedule)).hexdigest())
            with pytest.raises(ValueError):
                p.order(seed, n, stage)
    assert len(seen) == 30


def test_partitions():
    assert [len(p.sections(k)) for k in p.d.PANELS] == [5, 2, 1]
    for k, n in p.d.SIZES.items():
        ids = list(range(n))
        assert [v for group in p.sections(k) for v in ids[group]] == ids
        for sl in p.sections(k):
            count = sl.stop - sl.start
            assert count % 4 == 0 and count % 16 == (8 if k == "repeat" else 0)
    with pytest.raises(ValueError):
        p.sections("valid")


def test_adjacent_holes_and_wrap():
    settings = p.settings()["encoding"]
    for pair in p.d.PAIRS:
        draft = p.d.pattern("3012123331120230", pair)
        body, markers = p.question(draft, settings)
        assert " ".join(draft) in body
        assert len(markers) == len(set(markers)) == 16
        for i, marker in enumerate(markers):
            a, b = divmod(i, 4)
            left, right = pair
            w = draft.replace("X", str(a)).replace("Y", str(b))

            def patch(s, n):
                return (s[-1] + s + s[0])[n : n + 3]

            location = patch(draft.replace("X", "4").replace("Y", "5"), i)
            assert marker == f" {a}{b}:{patch(w, left)}/{patch(w, right)}@{i:02d}:{location}="
    with pytest.raises(ValueError):
        p.question("Y0X", settings)
