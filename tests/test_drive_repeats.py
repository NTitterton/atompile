"""Match starts by drive, launch, machine and installation across repeat panels."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile import cli, comparison, guide, repeats


class Examples:
    """Equal totals can hide lost and gained starts in the same column."""

    def __init__(self):
        self.panels = []
        self.measurements = []
        for stage in ("test", "refine", "endurance"):
            for i in range(comparison.COUNTS[stage]):
                uid = f"{stage}.{i:04}"
                # Change candidate indices between panels. Preserve the physical machines.
                for j, label in enumerate(("new", "catalog")):
                    key = 1 - j if stage == "refine" else j
                    passed = []
                    for d, drive in enumerate(comparison.DRIVES):
                        failures = 0
                        for s, case in enumerate(comparison.CASES):
                            bad = (
                                (d, s) == (1, 3)
                                and j == 0
                                and i == {"test": 0, "refine": 1, "endurance": 2}[stage]
                            )
                            failures += bad
                            self.measurements.append(
                                dict(
                                    id=uid,
                                    candidate=key,
                                    case=case,
                                    drive=drive,
                                    admissible=not bad,
                                    credit=float(not bad),
                                    positive_work_ev=1.0,
                                    delta_energy_ev=0.0,
                                    load_work_ev=1.0,
                                    ideal_work_ev=1.0,
                                )
                            )
                        passed.append(4 - failures)
                    n = sum(passed)
                    self.panels.append(
                        dict(
                            id=uid,
                            candidate=key,
                            labels=[label],
                            build={"clock": j},
                            installation={"span": float(i)},
                            passed=n,
                            score=(1 if n == 8 else n / 16),
                            speed_passed=passed[0],
                            torque_passed=passed[1],
                            work_tiebreak=passed[1] / 4,
                        )
                    )

    def batches(self, table, split, *, columns):
        assert split == "test"
        t = pa.Table.from_pylist(getattr(self, table)[::-1])
        if columns is not None:
            t = t.select(columns)
        yield from t.to_batches(119)


def test_follow_one_launch_across_all_runs(capsys):
    db = Examples()
    report = repeats.measure(db, "two-drives")
    left = report["results"]["new"]
    first = left["refine"]
    assert first["complete"] == dict(
        count=24, original=23, repeat=23, kept=22, lost=1, gained=1, neither=0
    )
    assert first["drives"]["speed"]["starts"]["kept"] == 96
    assert first["drives"]["torque"]["by_case"]["cold_reverse"] == first["complete"]
    assert first["changed"] == [
        dict(installation=i, drive="torque", case="cold_reverse", original_pass=bool(i))
        for i in range(2)
    ]
    assert left["endurance"]["complete"]["kept"] == 30
    assert left["all_three"] == dict(
        installations=24,
        starts=192,
        passed=189,
        original_complete=23,
        complete=21,
        indices=list(range(3, 24)),
    )
    assert report["results"]["catalog"]["all_three"]["complete"] == 24
    repeats.show(json.loads(json.dumps(report)))
    output = capsys.readouterr().out
    assert all(k in output for k in ("Lost", "Gained", "torque starts", "21/24", "24/24"))


@pytest.mark.parametrize("key", ["build", "installation"])
def test_refuse_different_pairs(key):
    db = Examples()
    for r in db.panels:
        if r["id"].startswith("endurance."):
            r[key][next(iter(r[key]))] += 1
    with pytest.raises(ValueError, match="changed the machine"):
        repeats.measure(db, "two-drives")


def test_repeats_require_an_original_test():
    with pytest.raises(ValueError, match="distinct designs"):
        repeats.measure(Examples(), "two-drives", "new", "new")
    with pytest.raises(ValueError, match="paired"):
        repeats.changes(np.zeros(2, dtype=bool), np.zeros(3, dtype=bool))
    args = cli.parser().parse_args(["compare", "fixed-torque", "--panel", "endurance", "--repeats"])
    with pytest.raises(ValueError, match="--panel"):
        cli.run(args)


@pytest.mark.parametrize(
    "name,totals",
    [
        ("fixed-gears", (20, 17)),
        ("fixed-torque", (3, 3)),
        ("designer-control", (16, 16)),
        ("motor-league", (1, 1)),
        ("two-drives", None),
    ],
)
def test_optional_hub_repeats(name, totals, capsys):
    root = Path("artifacts/experiments")
    if name not in guide.read()["editions"] or not (root / name / "manifest.json").exists():
        pytest.skip("Install the optional public comparison tables")
    cli.run(cli.parser().parse_args(["compare", name, "--repeats", "--json", "--root", str(root)]))
    item = json.loads(capsys.readouterr().out)
    assert item["manifest"] == guide.read()["editions"][name]["manifest"]
    if totals:
        assert (
            tuple(item["results"][item[k]]["all_three"]["complete"] for k in ("left", "right"))
            == totals
        )
    for role, result in item["results"].items():
        for panel, n in (("refine", 24), ("endurance", 32)):
            per = result[panel]
            v = per["starts"]
            assert v["count"] == n * (8 if name == "two-drives" else 4)
            assert len(per["changed"]) == v["gained"] + v["lost"]
            assert v["original"] == v["kept"] + v["lost"]
            assert v["repeat"] == v["kept"] + v["gained"]
            if name == "two-drives":
                ref = json.loads(Path("reports/two-drives.json").read_bytes())["panels"][panel][
                    "results"
                ][role]
                assert v["repeat"] == ref["passes"] and per["complete"]["repeat"] == ref["complete"]
    if name == "fixed-torque":
        assert item["results"]["trained"]["all_three"]["indices"] == [7, 15, 23]
        assert item["results"]["original"]["all_three"]["indices"] == [15, 17, 19]
