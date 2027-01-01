"""Standard library Torque Bids scorer. Keep every drawing in the denominator."""

import json

import pytest

from examples.benchmark import torque_bids as b


def lines(items):
    return b.transfer.lines(items)


def panel():
    return [[1] * 7 + [int(j in {0, 4, 24, 5, 18})] for j in range(28)]


def test_blind(monkeypatch, tmp_path):
    original = b.read

    def restricted(k):
        assert k == "torque-bids-questions"
        return original(k)

    monkeypatch.setattr(b, "read", restricted)
    for track, n in (("direct", 4), ("forecast", 28)):
        packet = b.export(track, b.inputs())
        assert set(packet) == {"questions.jsonl"}
        rows = [json.loads(line) for line in packet["questions.jsonl"].splitlines()]
        assert len(rows) == n and [row["id"] for row in rows] == b.ids(track)
        assert all(
            set(row) == {"id", "prompt"}
            and not any(
                word in row["prompt"]
                for word in ["1070", "shifted", "loss", "original-", "four-", "shared"]
            )
            for row in rows
        )
        assert [
            len([x for x in row["prompt"].splitlines() if x[0].isdigit() and x[0] == "1"])
            for row in rows
        ] == [28 // n] * n
        b.main(["export", track, str(tmp_path / track)])
        assert (tmp_path / track / "questions.jsonl").read_bytes() == packet["questions.jsonl"]
        with pytest.raises(SystemExit):
            b.main(["export", track, str(tmp_path / track)])


def test_direct_payments():
    offers = dict(loss=1065, original=1000, shared=1055, spring=0)
    raw = b.replay("direct", offers)
    x = b.score("direct", raw, panel())
    assert x["bids"] == offers and not x["invalid"] and not x["issues"]
    assert x["result"] == dict(
        credited=dict(loss=1065, original=0, shared=1055, spring=0),
        mean_pN_nm=530,
        failed=1,
        best=3,
        abstained=1,
        regret_pN_nm=1040,
    )


def test_forecast_all_or_nothing():
    y = panel()
    v = b.replay("forecast", y)
    x = b.score("forecast", v, y)
    assert x["result"]["best"] == 4 and x["brier"] == 0 and x["result"]["abstained"] == 1
    assert x["bids"] == dict(loss=1065, original=1040, shared=1055, spring=0)
    x = b.score("forecast", b"\n".join(v.splitlines()[:-1]), y)
    assert x["result"]["best"] == 3 and x["result"]["abstained"] == 0
    assert x["issues"] == {"missing": 1} and x["bids"]["spring"] is None
    assert x["invalid"] == 1 and x["brier"] == pytest.approx(1 / 28)
    yhat = [[0.5] * 8 for _ in range(28)]
    yhat[25][0] = 0.49999999999
    assert b.offers("forecast", yhat) == [1065, 1060, 1065, 1065]


def test_invalid_responses():
    data = (
        lines(
            [
                dict(id="direct-00", torque_pN_nm=True),
                dict(id="direct-01", torque_pN_nm=1065),
                dict(id="direct-01", torque_pN_nm=0),
                dict(id="direct-02", torque_pN_nm=1055, evidence="ignored"),
                dict(id="other", torque_pN_nm=1000),
            ]
        )
        + b'{"id":"direct-03","id":"direct-03"}\n{}\n\xff\n'
    )
    x = b.score("direct", data, panel())
    assert x["invalid"] == 4 and not x["result"]["best"] and not x["result"]["abstained"]
    assert x["issues"] == dict(invalid=2, duplicates=1, missing=1, unknown=1, unreadable=3)
    assert x["result"]["mean_pN_nm"] == 0
    for bad in [b" " * (b.files.MAX_BYTES + 1), b"{}\n" * 4097]:
        with pytest.raises(ValueError):
            b.decoded("direct", bad)


@pytest.mark.parametrize("v", [1070, 1050.0, True, "1055", None, [], 1])
def test_bad_bids(v):
    assert not b.valid("direct", v)


@pytest.mark.parametrize(
    "v", [[-1] * 8, [0] * 7, [1, 2] * 4, [True] * 8, [float("inf")] * 8, [10**1000] * 8, "x"]
)
def test_bad_forecast(v):
    assert not b.valid("forecast", v)


def test_inconsistent_outcome():
    row = dict(status="resolved", returns=True, along_mdeg=40, passed=True)
    d = dict(
        protocol=b.SCHEDULE,
        attempts=320,
        baseline_checks=24,
        directions={f"{a}-{n}": {k: row.copy() for k in b.LABELS} for a in b.ARMS for n in b.GRID},
    )
    assert b.truth(d) == [[1] * 8] * 28
    d["directions"]["loss-1065"]["26-"]["along_mdeg"] = 40.000001
    with pytest.raises(ValueError):
        b.truth(d)


@pytest.mark.skipif("torque-bids" not in b.PINS, reason="Waiting for force results")
def test_public_results(capsys):
    b.main(["verify"])
    assert json.loads(capsys.readouterr().out)["checked"] == 44
