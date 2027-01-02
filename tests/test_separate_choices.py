"""The reversal moves both roles as a unit. Count rounded ties separately."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import separate_choices as c
from atompile.fetch import digest

s, p, d = c.study, c.p, c.d


def test_moves_and_ties(monkeypatch):
    def forecasts(logits):
        assert set(logits) == set(p.names())
        reverse = bool(logits["base"][0, -2])
        constant = [p.SCALE // 16] * 16

        def top(i):
            z = [p.SCALE * int(k == i) for k in range(16)]
            return [z[::-1] if reverse else z] * 480

        return {
            "designer": {"base": [constant] * 480, **dict.fromkeys(p.STAGES, top(1))},
            "inspector": dict.fromkeys(p.STAGES, top(12)),
        }

    monkeypatch.setattr(c.baseline, "forecasts", forecasts)
    z = np.zeros((1920, 32), np.float32)
    z[480:960, 0] = 1
    z[1440:, -2] = 1
    records = {k: z.copy() for k in c.PLAYERS}
    answers, replay = c.decide(records)
    assert replay["raw"]["changed"] == 0 and replay["raw"]["scores"] == 291840
    for i, role in enumerate(p.ROLES):
        panel = answers["shuffled"][role]
        assert set(panel) == set(c.TEAMS)
        assert panel["league"] == [
            item[i][1 if i == 0 else 12] for item in s.orders("test", "shuffled")
        ]
        assert answers["reversed"][role]["fixed"] == panel["fixed"]
        assert replay["decisions"][role]["league"] == dict(
            changed=0, identical=480, ties=0, tie_only=0, other_changes=0
        )
        assert replay["decisions"][role]["base"]["tie_only"] == 480
    records["base"][1440, 0] = -0.5
    records["base"][1440, 1] = -0.0
    check = c.reverse_scores(records)
    assert check["changed"] == 1 and check["maximum"] == 0.5 and check["bit_changes"] == 2
    assert check["players"]["base"]["drawings"] == 1
    records.pop("base")
    with pytest.raises(ValueError):
        c.decide(records)


def test_change_needs_a_cause():
    a = [0, 1]
    with pytest.raises(ValueError, match="without a tie"):
        c.resolutions([a], [a[::-1]], [0], [1])
    assert c.resolutions([a], [a], [0], [1])["other_changes"] == 1


def test_original_weights_and_receipt_shape():
    assert len(c.PLAYERS) == 19 and c.PLAYERS[0] == "base"
    assert c.READOUTS == 1_167_360
    old = d.read(s.original.FIT, s.settings()["sources"][str(s.original.FIT)])
    assert len(c.expected(old)) == 18
    z = deepcopy(old)
    z["run"]["seeds"][str(p.SEEDS[0])]["fixed"]["adapters"]["inspector"] = "x"
    with pytest.raises(ValueError):
        c.expected(z)
    if s.TOKENS.exists():
        with pytest.raises(ValueError):
            c.validate(old, s.token_report(digest(s.TOKENS)), {})


def test_fitted():
    if not s.FIT.is_file():
        pytest.skip("Awaiting the separate fit")
    panels, trained = c.fitted(digest(s.FIT))
    assert len(panels) == 8 and len(c.expected(trained)) == 18
    doc = s.token_report(trained["plan"]["prompts"])
    probe = d.read(s.PROBE, trained["plan"]["probe"])
    for field in ("optimizer", "protocol", "probe", "payoffs", "prompts"):
        edited = deepcopy(trained)
        edited["plan"][field] = 0
        with pytest.raises(ValueError):
            c.validate(edited, doc, probe)


def test_full_predictions():
    if not c.REPORT.exists():
        pytest.skip("Awaiting the independent-marker readouts")
    doc = c.locked(digest(c.REPORT))
    assert doc["readouts"] == c.READOUTS and doc["questions"] == 480
    assert doc["plan"] == digest(s.PLAN) and doc["raw"] == digest(c.RAW)
    assert doc["reversal"]["raw"]["scores"] == 291840
    assert set(doc["choices"]) == set(s.VIEWS)
