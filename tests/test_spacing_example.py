"""Cross-check the recorded spacing results with the standalone example."""

import runpy
from pathlib import Path

import pytest

example = runpy.run_path("examples/assembly/spacing.py")
intervals = example["intervals"]
limits = example["limits"]
paired = example["paired"]


def test_grade_all_intervals():
    rows = list(intervals())
    assert len(rows) == 1152
    assert list(paired(rows)) == [
        dict(
            step="5fs",
            starts=16,
            first_clear=1,
            all_clear=0,
            settled=15,
            support=15,
            clearance=14,
            phase=9,
        ),
        dict(
            step="1.25fs",
            starts=16,
            first_clear=2,
            all_clear=0,
            settled=15,
            support=14,
            clearance=9,
            phase=9,
        ),
        dict(
            step="either",
            starts=16,
            first_clear=1,
            all_clear=0,
            settled=16,
            support=16,
            clearance=15,
            phase=9,
        ),
    ]
    first = next(
        r
        for r in rows
        if r["drawing"] == "both-34-042" and r["setting"] == "nominal" and r["position"] % 2
    )
    with pytest.raises(ValueError, match="Repeated"):
        list(paired(rows + [first]))
    rows.remove(first)
    with pytest.raises(ValueError, match="Incomplete"):
        list(paired(rows))


@pytest.mark.parametrize("speed", [0.9, 1.1])
def test_inclusive_limits(speed):
    boundary = dict(
        peak_nN=8, late_speed_ratio=speed, phase_teeth=0.3, clearance_ratio=0.68, faults=""
    )
    assert limits(boundary) == []
    for key in boundary.keys() - {"faults"}:
        for bad in [float("nan"), float("inf"), -float("inf")]:
            with pytest.raises(ValueError, match="Nonfinite"):
                limits({**boundary, key: bad})
    with pytest.raises(ValueError, match="failure list"):
        limits(dict(boundary, peak_nN=8.00000001))
    assert set(
        limits(
            dict(
                boundary,
                peak_nN=9,
                late_speed_ratio=1.2,
                phase_teeth=0.31,
                clearance_ratio=0.67,
                faults="settled phase clearance support",
            )
        )
    ) == {"settled", "support", "clearance", "phase"}


def test_check_both_files_before_reading(tmp_path):
    path = tmp_path / "score.json"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="published"):
        list(intervals(path))
    path.write_bytes(Path("reports/shaft-spacing.json").read_bytes())
    path.with_suffix(".json.gz").write_bytes(b"")
    with pytest.raises(ValueError, match="archive"):
        list(intervals(path))
