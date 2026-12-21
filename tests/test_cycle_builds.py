"""The selector sees paired comparisons, including ties and failures."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("robust_platform")


def small(r):
    rows = []
    for build in r.ORDER:
        for i in ("a", "b", "c"):
            for j, arm in enumerate(r.TARGETS):
                for k in r.CASES:
                    if i == "a":
                        score = 0.5 if j == 0 else (0.501 if build == "spark_5" else 0.25)
                    elif i == "b":
                        score = 0.9 if j == 1 else 0.1
                    else:
                        score = 0.0
                    rows.append(
                        dict(
                            build=build,
                            id=i,
                            mesh="pair",
                            teacher=arm,
                            code=f"04{j}",
                            condition=k,
                            token=f"{i}{j}{k}",
                            status="completed",
                            admissible=int(score > 0),
                            delivery=score,
                        )
                    )
    return rows


def test_switching_labels_at_ties_and_cost_of_transfer(report):
    s = report.compare(*report.read(report.data(small(report)), report.ORDER))
    assert s["unanimous"] == 2 and s["patterns"] == {"NSSS": 1, "NNNN": 1, "SSSS": 1}
    a = s["transfer"]["spark_5"]["mac_2.5"]
    assert a["changed"] == 1 and a["margin_under_one_point"] == 1
    assert a["mean_loss"] == pytest.approx(0.25 / 3)
    assert a["transferred_delivery"] == pytest.approx(1.15 / 3)
    b = s["transfer"]["mac_2.5"]["spark_5"]
    assert b["changed"] == 1 and b["mean_loss"] == pytest.approx(0.001 / 3)


def test_rejects_different_codes_and_credit_on_failures(report):
    rows = small(report)
    for subset in (
        rows[1:],
        rows + rows[:1],
        [dict(rows[0], code="new"), *rows[1:]],
        [dict(rows[0], admissible=0), *rows[1:]],
    ):
        with pytest.raises(ValueError):
            report.read(report.data(subset), report.ORDER)


def test_only_final_sum_can_have_roundoff(report):
    a = dict(total=1.0, unconditional_delivery=0.85)
    assert report.replay_equal(a, dict(a, unconditional_delivery=0.85 + 3e-15))
    assert not report.replay_equal(a, dict(a, total=1.0 + 2e-16))
    assert not report.replay_equal(a, dict(a, unconditional_delivery=0.8501))
    assert not report.replay_equal(a, dict(a, missing=1))


def test_published_comparison(report):
    folder = Path("reports")
    outcome = report.verify(folder)
    assert outcome["unanimous"] == 1348
    assert sum(outcome["patterns"].values()) == 1414
    assert outcome["measurements"]["spark_5"]["changed"] == 479
    assert [
        outcome["transfer"][a][b]["changed"]
        for a, b in (
            ("spark_5", "mac_5"),
            ("spark_2.5", "mac_2.5"),
            ("spark_5", "spark_2.5"),
            ("mac_5", "mac_2.5"),
        )
    ] == [1, 3, 63, 65]
    for version in report.ORDER:
        record = outcome["measurements"][version]
        assert record["robust_target"]["grades"] == record["nominal_target"]["grades"] == 5656
        assert record["robust_target"]["mean"] - record["nominal_target"]["mean"] > 0.05


def test_per_request_transfer(report):
    import csv
    import math

    folder = Path("reports")
    raw = report.choices(folder)
    assert (folder / report.DECISIONS).read_bytes() == raw
    rows = list(csv.DictReader(raw.decode("ascii").splitlines()))
    assert len({r["id"] for r in rows}) == len(rows) == 1414
    loss = []
    for r in rows:
        for build in report.ORDER:
            better = "nominal_target" if float(r[f"margin_{build}"]) > 0 else "robust_target"
            assert r[build] == r[better]
        assert int(r["stable"]) == int(len({r[b] for b in report.ORDER}) == 1)
        if r["spark_5"] != r["mac_2.5"]:
            loss.append(abs(float(r["margin_mac_2.5"])))
    assert len(loss) == 66
    assert math.fsum(loss) / len(rows) == pytest.approx(0.00206553665)
