"""Physical options must move with their own neighborhood and label."""

import numpy as np
import pytest

from atompile import marker_order as m
from atompile.fetch import digest


def test_example_and_all_orders():
    cfg = m.settings()
    assert cfg["primary"]["change"] == "cuts"
    encoding = m.p.settings()["encoding"]
    q = "XY" + "0" * 14
    expected = [
        " 00:000/000@00:045=",
        " 33:033/330@00:045=",
        " 00:000/000@15:004=",
        " 33:033/330@15:004=",
    ]
    assert [m.render(q, encoding, k)[1][0] for k in m.ORDERS] == expected
    panel = m.p.design(cfg["sources"][str(m.d.PLAN)])["test"]
    for s in panel:
        text, markers = m.p.question(s, encoding)
        for name in m.ORDERS:
            head, items = m.render(s, encoding, name)
            assert text == head
            for part, swap in enumerate((name in ("cuts", "both"), name in ("openings", "both"))):
                assert [x.split("@")[part] for x in items] == [
                    x.split("@")[part] for x in (markers[::-1] if swap else markers)
                ]


def test_bad_move():
    for j, k, r in [
        (True, "both", "designer"),
        (16, "both", "inspector"),
        (4, "raw", "designer"),
        (1, "original", "rater"),
    ]:
        with pytest.raises(ValueError):
            m.physical(j, k, r)
    with pytest.raises(ValueError):
        m.render("XY" + "0" * 14, {"question": "x", "marker": "x"}, "both")
    with pytest.raises(ValueError):
        m.decide({})


def test_position_and_averaging(monkeypatch):
    monkeypatch.setattr(m, "N", 2)
    base = np.zeros((8, 32), np.float32)
    values = {k: base.copy() for k in m.PLAYERS}
    for key, z in values.items():
        if key.startswith("designer-league-"):
            z[0::2, 3] = 10
            z[1::2, 3] = 10
            z[5, 3] = z[7, 3] = 0
            z[5, 11] = z[7, 11] = 15
        if key.startswith("inspector-fixed-"):
            z[:, 7] = 10
    events = m.decide(values)
    assert events["original"]["designer"]["league"] == [1, 1]
    assert events["cuts"]["designer"]["league"] == [14, 14]
    assert events["openings"]["designer"]["league"] == [1, 5]
    assert events["both"]["designer"]["league"] == [14, 10]
    assert events["average"]["designer"]["league"] == [1, 5]
    assert events["cuts"]["inspector"]["fixed"] == [3, 3]
    assert events["openings"]["inspector"]["fixed"] == [12, 12]
    assert events["average"]["inspector"]["fixed"] == [3, 3]
    assert events["openings"]["designer"]["base"] == [0, 0]
    assert events["openings"]["inspector"]["base"] == [15, 15]
    assert events["average"]["inspector"]["base"] == [0, 0]


def test_historical_inputs():
    spec = m.settings()["sources"]
    old = m.d.read(m.p.PRED, spec[str(m.p.PRED)], m.p.LIMIT)
    bank = m.d.read(m.p.RAW, spec[str(m.p.RAW)], m.prior.LIMIT, packed=True)
    checks = {"forward": {str(e["part"]): e for e in old["runs"][0] if e["case"] == "test"}}
    raw = {str(i): bank["test-" + str(i)] for i in range(2)}
    columns = {k: m.query.unpack(row, m.PLAYERS, 240) for k, row in raw.items()}
    votes = m.prior.forecasts(
        {k: np.concatenate([v[k] for v in columns.values()]) for k in m.PLAYERS}
    )
    votes["inspector"]["base"] = votes["designer"]["base"]
    choices = {
        "original": {
            role: {team: [m.prior.winner(a) for a in votes[role][team]] for team in m.TEAMS}
            for role in m.p.ROLES
        }
    }
    m.original(choices, raw, checks)
    raw["1"]["base"] = raw["0"]["base"]
    with pytest.raises(ValueError):
        m.original(choices, raw, checks)


def test_registered_votes():
    if not m.REPORT.exists():
        pytest.skip("Reordered logits pending")
    r = m.locked(digest(m.REPORT))
    assert r["readouts"] == 1_167_360 and r["original"] == 291840
    assert set(r["choices"]) == {"original", "cuts", "openings", "both", "average"}
