"""A practice copy must depend on the prompts alone, in both orders."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from atompile import practice as p
from atompile import practice_scores as packet

SCRIPT = Path("scripts/workshop/practice_form.py")
PAGE = packet.HOME / "practice.html"


def embedded():
    raw = PAGE.read_text(encoding="utf-8")
    marker = '<script id="data" type="application/json">'
    first, second = raw.split(marker)
    data, tail = second.split("</script>", 1)
    assert "<" not in data
    assert "default-src 'none'" in first
    assert not re.search(
        r"\b(?:fetch|XMLHttpRequest|localStorage|sessionStorage|WebSocket)\b", tail
    )
    return p.parse(data)


def test_form_repeats_only_frozen_questions():
    pool = embedded()
    assert set(pool) == {"original", "rotated", "version"}
    assert pool["version"] == p.RECEIPT
    assert pool["original"] + pool["rotated"] == packet.questions()
    assert len(pool["original"]) == 384
    assert len(pool["rotated"]) == 288


@pytest.mark.parametrize("view", p.ORDERS)
def test_choice_presentation(view):
    for q in embedded()[view]:
        lines = q["prompt"].splitlines()
        labels = [(i, t[0]) for i, t in enumerate(lines) if re.match("^[A-F] ", t)]
        start = labels[0][0]
        assert labels == list(enumerate(p.LETTERS, start))
        assert len(lines) - start == (9 if q["event"] == "repair" else 7)
        assert not any(t.startswith(" ") or "  " in t for t in lines[start : start + 6])
        if q["event"] == "repair":
            assert lines[start - 1].startswith("start ")
            assert lines[start + 6].startswith("Draft outcomes")


def test_regenerate_without_labels(tmp_path):
    folder = tmp_path / "examples/benchmark"
    reports = tmp_path / "reports"
    folder.mkdir(parents=True)
    reports.mkdir()
    for name in ("questions.jsonl", "rotated.jsonl"):
        (folder / name).write_bytes((packet.HOME / name).read_bytes())
    receipt = packet.INPUTS
    (reports / receipt.name).write_bytes(receipt.read_bytes())
    opts = [sys.executable, "-I", str(SCRIPT.resolve()), "--write", PAGE]
    subprocess.run(opts, cwd=tmp_path, check=True)
    assert (tmp_path / PAGE).read_bytes() == PAGE.read_bytes()
    # Neither a different question nor a stale receipt can replace a user's form.
    assert subprocess.run(opts, cwd=tmp_path, capture_output=True).returncode
    (folder / "rotated.jsonl").write_bytes(b"")
    bad = tmp_path / "other.html"
    assert subprocess.run([*opts[:-1], bad], cwd=tmp_path, capture_output=True).returncode
    assert not bad.exists()


def test_both_views_score_independently():
    groups = embedded()

    def responses(view):
        for q in groups[view]:
            x = {"id": q["id"], "answer": "B"}
            if q["event"] == "forecast":
                x["probability"] = 0.37
            yield json.dumps(x)

    for view, expected in zip(p.ORDERS, (1, 4), strict=True):
        entries, issues = p.submission(responses(view), groups["original"], view)
        assert not issues
        assert len(entries) == len(groups[view])
        assert entries["output.000"] == (expected, 0)
        if view == "original":
            assert entries["forecast.000"] == (1, 0.37)
        else:
            assert "forecast.000" not in entries
