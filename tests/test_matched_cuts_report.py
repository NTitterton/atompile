"""End-to-end fake-credit control on the fixed drawings, without test outcomes."""

import numpy as np
import pytest

from atompile.fetch import digest
from scripts.workshop import matched_cuts as audit

m = audit.match
g = audit.game


def test_protocol():
    assert audit.settings()["questions"] == 480


def fake():
    questions = m.game.drawings()["test"]
    sites = m.blocks(questions)
    table = np.zeros((480, 16, 16), np.int64)
    reg = np.zeros((480, 16), np.int64)
    actions = ["00"] * 480
    openings = [0] * 480
    for team in sites:
        for j, i in enumerate(team):
            actions[i] = g.d.ACTIONS[j]
            table[i, j, :] = 7_000_000
            table[i, j, j] = 0
            reg[i, j] = 105
            table[i, 4, j] = 8_000_000
            reg[i, 4] = 8
            openings[i] = j
    names = [*g.p.STAGES, *[f"{stage}-{seed}" for seed in g.p.SEEDS for stage in g.p.STAGES]]
    votes = {n: actions.copy() for n in (*names, "local", "base")}
    for name in ("zero", "constant", "position"):
        votes[name] = ["00"] * 480
    tests = {n: openings.copy() for n in names}
    return questions, table, reg, votes, tests


def test_synthetic_panel():
    q, board, n, votes, tests = fake()
    score = g.report(q, board, n, votes, tests)
    a, r = audit.panel(q, board, n, votes, tests, score)
    assert a["design"]["league"]["difference"] == 105 / 128
    assert a["starts"]["league"]["difference"] == 105
    assert a["design"]["zero"]["difference"] == 0
    assert a["inspection"]["league"]["difference"] == 1
    assert a["shuffled"]["mean"] == 105 / 512
    assert a["shuffled"]["above"] == a["shuffled"]["same"] == 0
    assert a["shuffled"] == audit.reference(r["design"]["league"], True)
    observed = list(zip(board.tolist(), n.tolist(), strict=True))
    pairs = [list(zip(x, y, strict=True)) for x, y in observed]
    assert m.compare(q, pairs, votes["league"], tests["league"]) == dict(
        design=a["design"]["league"],
        starts=a["starts"]["league"],
        inspection=a["inspection"]["league"],
        shuffled=a["shuffled"],
    )
    score["actors"]["league"]["credit"] += 1
    with pytest.raises(ValueError, match="original benchmark"):
        audit.panel(q, board, n, votes, tests, score)


def test_invalid_control():
    q, board, n, votes, tests = fake()
    votes["position"] = votes["league"].copy()
    score = g.report(q, board, n, votes, tests)
    with pytest.raises(ValueError, match="location-only"):
        audit.panel(q, board, n, votes, tests, score)


def test_released():
    if not audit.OUT.exists() and not audit.RAW.exists():
        pytest.skip("Wait for the frozen submissions and both test panels")
    d = g.d
    doc = d.read(audit.OUT, digest(audit.OUT))
    assert doc["protocol"] == audit.PIN and doc["grades"] == digest(g.p.RESULTS)
    body = d.read(audit.RAW, digest(audit.RAW), packed=True)
    assert audit.hashlib.sha256(d.encode(body)).hexdigest() == doc["archive"]
    assert len(body["sites"]) == 120
    assert doc["shuffled"] == audit.reference(body["design"]["league"], True)
