"""Recover a two-drive comparison twice, once with all rows and once as a reader."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile import comparison as c
from nanollm.workshop import tooth_rows
from nanollm.workshop import two_results as r


def trial(accept, drive, load):
    has_torque = drive == "torque"
    value = min(1.0, load / 4) if has_torque else load / 8
    row = dict(
        status="completed",
        admissible=accept,
        credit=value if accept else 0.0,
        positive_work_ev=6.0,
        delta_energy_ev=-2.0,
        load_work_ev=load,
        ideal_work_ev=4 if has_torque else None,
    )
    faults = [] if accept else ["support"]
    if has_torque:
        return dict(**row, failures=faults, throughput=0.97, follower_turns=-0.97, torque_pn_nm=500)
    return dict(**row, failed=faults)


class Tables:
    def __init__(self, n=24):
        self.panels = []
        self.measurements = []
        self.records = [[], []]
        for i in range(n):
            for j in (0, 1):
                common = dict(id=f"refine.{i:04}", candidate=j)
                counts = {}
                pair = {}
                for k, drive in enumerate(c.DRIVES):
                    cases = []
                    for slot, case in enumerate(c.CASES):
                        accept = (i + j * slot + k) % 5 != 0
                        item = trial(accept, drive, 3 + i % 4)
                        cases.append(item)
                        self.measurements.append(dict(**common, drive=drive, case=case, **item))
                    pair[drive] = cases
                    counts[drive + "_passed"] = sum(x["admissible"] for x in cases)
                score, work = tooth_rows.score(pair)
                self.records[j].append(pair)
                self.panels.append(
                    dict(
                        **common,
                        installation={"start": i},
                        build={"clock": j},
                        labels=[["new", "recut"], ["catalog"]][j],
                        **counts,
                        passed=sum(counts.values()),
                        score=score,
                        work_tiebreak=work,
                    )
                )

    def batches(self, name, split, *, columns):
        assert split == "test"
        table = pa.Table.from_pylist(getattr(self, name)[::-1])
        if columns:
            table = table.select(columns)
        yield from table.to_batches(33)


def check_metrics(expected, read):
    for metric, item in read["estimates"].items():
        for key in ("left", "right", "delta", "interval", "higher", "lower"):
            assert item[key] == pytest.approx(expected[metric][key], abs=1.1e-12)
    for k in c.DRIVES:
        drive = read["drives"][k]
        for metric, item in drive["estimates"].items():
            for key in ("left", "right", "delta", "interval"):
                assert item[key] == pytest.approx(expected[k][metric][key], abs=1.1e-12)
        common = expected[k]["common"]
        assert drive["shared"]["starts"] == common["starts"]
        if common["starts"]:
            for side in ("left", "right"):
                for key, value in drive["shared"][side].items():
                    assert value == pytest.approx(common[side][key], abs=1e-10)


def test_independent_recovery(capsys):
    db = Tables()
    take = np.random.default_rng(2731485).integers(24, size=(8192, 24))
    (a, x), (b, y) = map(r.summarize, db.records)
    assert a["passes"] > b["passes"]
    assert a["complete"] > b["complete"]
    roles = c.read(db, "two-drives", "refine")
    assert roles["new"] == roles["recut"]
    got = c.summarize("two-drives", "refine", roles)
    check_metrics(r.compare(x, y, take, [5, 95]), got)
    assert got["primary"] is None
    assert got["starts"] == 192
    assert got["estimates"]["complete"]["left"] == pytest.approx(a["complete"] / 24)
    c.show(got)
    output = capsys.readouterr().out
    assert "All eight pass" in output and "Steady torque" in output and "0 starts" not in output


@pytest.mark.parametrize(
    "damage", ["unknown", "duplicate", "incomplete", "count", "work", "score", "alias", "swap"]
)
def test_corrupt_rows(damage):
    db = Tables()
    p, m = db.panels, db.measurements
    if damage == "unknown":
        m[0]["drive"] = "something"
    elif damage == "duplicate":
        m.append(m[1])
    elif damage == "incomplete":
        m.pop(2)
    elif damage == "count":
        p[0]["torque_passed"] += 1
    elif damage == "work":
        p[3]["work_tiebreak"] += 0.001
    elif damage == "score":
        p[7]["score"] += 0.001
    elif damage == "alias":
        p[1]["labels"].append("new")
    else:
        m[1]["drive"] = "torque"
    with pytest.raises(ValueError):
        c.read(db, "two-drives", "refine")


def test_no_shared_pass():
    left = [dict(speed=[trial(False, "speed", 3)] * 4, torque=[trial(True, "torque", 3)] * 4)]
    right = [dict(speed=[trial(True, "speed", 3)] * 4, torque=[trial(False, "torque", 3)] * 4)]
    (_, x), (_, y) = map(r.summarize, (left, right))
    diff = r.compare(x, y, np.zeros((1, 1), dtype=int), [5, 95])
    for k in c.DRIVES:
        assert diff[k]["common"]["change"] is None and not diff[k]["common"]["starts"]
    assert diff["complete"]["delta"] == 0
    left[0]["torque"][0]["credit"] = 1.0
    with pytest.raises(ValueError):
        r.summarize(left)


def test_optional_public_tables():
    name = "two-drives"
    root = Path("artifacts/experiments") / name
    registry = c.guide.read()["editions"]
    if name not in registry or not (root / "manifest.json").is_file():
        pytest.skip("Install the optional public two-drive tables")
    db = c.Snapshot(root, sha256=registry[name]["manifest"])
    report = json.loads(r.REPORT.read_bytes())
    for stage, panel in report["panels"].items():
        summary = c.summarize(name, stage, c.read(db, name, stage))
        check_metrics(panel["paired"]["new-catalog"], summary)
        assert summary["primary"] == ("complete" if stage == "test" else None)
