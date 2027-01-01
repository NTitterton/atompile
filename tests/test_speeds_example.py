"""Cross-check the motor comparison without the numerical dependencies."""

import runpy

import pytest

demo = runpy.run_path("examples/assembly/speeds.py")


@pytest.fixture(scope="module")
def rows():
    return list(demo["records"]())


def test_motors(rows):
    assert len(rows) == 1536
    stats = list(demo["summary"](rows))
    assert [r["command"] for r in stats] == list(demo["METHODS"])
    assert [list(r.values())[1:] for r in stats] == [
        [16, 1, 0, 16, 16, 15, 9, 0],
        [16, 1, 0, 16, 16, 9, 9, 1],
        [16, 2, 0, 16, 15, 12, 9, 0],
        [16, 0, 0, 15, 14, 12, 9, 1],
    ]
    live = [
        r
        for r in rows
        if r["drawing"] == "both-34-042"
        and r["direction"] == "cold_forward"
        and r["position"] == 9
        and r["command"] == "live"
    ]
    assert [x["clear_so_far"] for x in live if x["step"] == "5fs"] == [1, 0, 0]
    assert [x["clear_so_far"] for x in live if x["step"] == "1.25fs"] == [1, 1, 1]
    assert next(r for r in live if r["step"] == "5fs" and r["interval"] == 2)[
        "late_speed_ratio"
    ] == pytest.approx(0.8938161874949195)
    assert [r["faults"] for r in live if r["step"] == "5fs"] == ["", "settled", ""]
    with pytest.raises(ValueError, match="Duplicate"):
        list(demo["summary"](rows + live))
    with pytest.raises(ValueError, match="every signed"):
        list(demo["summary"]([r for r in rows if r not in live]))


def test_thresholds():
    grade = demo["failures"]
    row = dict(
        status="completed",
        elapsed_ps=672,
        late_throughput=0.9,
        throughput=0.8,
        min_r_over_sigma=0.68,
        peak_phase_teeth=0.30,
        peak_reaction_nn=8,
        failures=[],
        admissible=True,
    )
    assert grade(row) == []
    assert grade(dict(row, throughput=1.2, late_throughput=1.1)) == []
    for k, v in [
        ("peak_reaction_nn", 9),
        ("min_r_over_sigma", 0.679),
        ("late_throughput", 0.8999),
        ("peak_phase_teeth", 0.31),
        ("throughput", 1.21),
        ("throughput", float("nan")),
        ("admissible", False),
    ]:
        with pytest.raises(ValueError):
            grade(dict(row, **{k: v}))


def test_seal(tmp_path):
    (tmp_path / "prepared-feedback.json").write_text("{}")
    with pytest.raises(ValueError, match="report"):
        list(demo["records"](tmp_path))
