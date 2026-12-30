"""Question-only exports are distinct from the grading package."""

import copy

import pytest

from atombench import edits, files, practice
from atompile import benchmark_prompts as api


@pytest.mark.parametrize("split", list(api.COUNTS["questions"]))
def test_text_packet_and_all_integrity_fields(split):
    if split in practice.QUESTIONS:
        prompts = practice.questions(split)
        original = files.read(files.EXAMPLES + practice.QUESTIONS[split])
    else:
        entry = edits.track(split)
        prompts = entry.questions()
        original = entry.export()["questions.jsonl"]
    rows = [api.fields(split, q, i) for i, q in enumerate(prompts)]
    assert api.lines(split, api.recover(split, rows)) == original
    assert len(rows) == api.COUNTS["questions"][split]
    assert rows[0]["choices"] == {"interiors": 20, "launch": 48}.get(split, 6)
    assert rows[0]["response"] == ("answer" if split in practice.QUESTIONS else "move")
    for extra in (
        {"answer": "A"},
        {"choices": True},
        {"view": "other"},
        {"position": False},
        {"prompt_sha256": "0" * 64},
        {"prompt": ""},
        {"id": "x"},
    ):
        with pytest.raises(ValueError):
            api.recover(split, [dict(rows[0], **extra), *rows[1:]])
    with pytest.raises(ValueError):
        api.recover(split, rows[:-1])
    tampered = copy.deepcopy(prompts)
    tampered[0]["prompt"] += " "
    with pytest.raises(ValueError, match="order"):
        api.recover(split, [api.fields(split, q, i) for i, q in enumerate(tampered)])


def test_clarify_unique_practice_count_and_rotation():
    assert sum(api.COUNTS["questions"].values()) == 896
    assert sum(n for k, n in api.COUNTS["questions"].items() if k != "rotated") == 608
    assert api.expected("original") != api.expected("rotated")
    with pytest.raises(ValueError):
        api.lines("review", [])
    with pytest.raises(ValueError):
        api.evidence(sha256="x")
