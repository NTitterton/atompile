"""Round-trip all frozen neighbor checks through the public AtomBench format."""

import base64
import hashlib
import json
from pathlib import Path

from examples.benchmark import inspect_launches as x

FORECAST = "ece62c8aee0e135cf58ee0eae573d82ed888d04c7601e57abd9f83f8ddd03936"
ORIGINAL = "a687923f13855808480fd729414ccb7e58f67f63a2d2d167b8d32d27ba364edc"
REPORTS = Path("reports")


def verified(name, sha):
    raw = (REPORTS / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha
    return json.loads(raw)


def test_scheduled_checks_are_eligible():
    saved = verified("tooth-context-choices.json", FORECAST)
    first = verified("inspection-choices.json", ORIGINAL)
    assert saved["inspection"] == ORIGINAL
    original = first["decisions"]["observed"]["tester"]
    probes = saved["choices"]
    assert sorted(probes) == [
        "adjacent",
        "adjacent-league",
        "adjacent-ridge",
        "league",
        "margin",
        "ridge",
        "second-ridge",
        "third-ridge",
    ]
    assert all(original[k] == probes[k] for k in ("margin", "league", "ridge"))
    cases = x.inputs()
    for name, value in probes.items():
        payload = x.replay("tester", {"tester": probes}, name)
        rows, issues = x.decoded(payload, cases)
        assert len(rows) == 2048 and not issues
        assert all(len(row) == 48 for row in rows)
        assert bytes(n for row in rows for n in row) == base64.b64decode(value, validate=True)


def test_disagreement_across_edits():
    saved = verified("tooth-context-choices.json", FORECAST)
    votes = {k: base64.b64decode(v, validate=True) for k, v in saved["choices"].items()}
    matrix = {
        k: {j: sum(a != b for a, b in zip(left, right, strict=True)) for j, right in votes.items()}
        for k, left in votes.items()
    }
    assert saved["disagreement"] == matrix
    assert 0 < matrix["adjacent-ridge"]["ridge"] < 2048 * 48
