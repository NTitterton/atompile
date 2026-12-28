"""Check the Motor League label exporter without a GPU, private run state or simulator."""

import copy
import json
from pathlib import Path

import pyarrow as pa
import pytest

from atompile import cli, guide
from atompile import motor_set as m


class Game:
    """One episode with an incorrect diagnosis and two edits clipped to the same build."""

    def __init__(self):
        prompt = m.MENU + " ".join(f"{i:03}" for i in (*range(42), 59, 60))
        parent = dict(driver=0, follower=0, span=79.0, axial=0, clock=0)
        edited = dict(parent, follower=59)
        self.d = dict(
            id="motor.000.00",
            round=0,
            lane=0,
            parent=parent,
            prompt=prompt,
            installation=dict(start=3, span=0, axial=0, load=0, pitch=0, diameter=0),
            choice=2,
            selected=edited,
            diagnosis=6,
            grade=0.0,
            passed=0,
        )
        self.replies = []
        self.trials = []
        for i, code in enumerate(
            [
                None,
                "005000059001000000",
                "006000059000000000",
                "006000000000000000",
                "006000059000000000",
            ]
        ):
            good = i not in (0, 3)
            if i:
                self.replies.append(
                    dict(
                        id=self.d["id"],
                        candidate=i,
                        code=code,
                        build=edited if good else parent,
                        passed=4 if good else 0,
                        grade=0.5 if good else 0.0,
                        retained=i == 2,
                        correct_diagnosis=i != 1,
                    )
                )
            for j, case in enumerate(m.comparison.CASES):
                load = 925 if j % 2 == 0 else -925
                credit = 0.5 if good else 0.0
                self.trials.append(
                    dict(
                        id=self.d["id"],
                        candidate=i,
                        case=case,
                        driver_start=3,
                        clock=13,
                        cold=j >= 2,
                        pitch_ps=42,
                        pitches=16,
                        requested_steps=33600,
                        dt_ps=0.02,
                        support_nn=8,
                        scale=1,
                        span_angstrom=79.0,
                        axial_angstrom=0.0,
                        load_pn_nm=load,
                        torque_pn_nm=load / 2,
                        admissible=good,
                        failures=[] if good else ["support"],
                        status="completed",
                        credit=credit,
                        ideal_work_ev=1.0,
                        load_work_ev=credit,
                        positive_work_ev=1.0,
                        delta_energy_ev=0.0,
                    )
                )

    def batches(self, name, split, *, columns, batch_size):
        assert split == "train"
        source = dict(decisions=[self.d], replies=self.replies, measurements=self.trials)[name]
        table = pa.Table.from_pylist(source)
        if columns is not None:
            table = table.select(columns)
        yield from table.to_batches(max_chunksize=3)


@pytest.fixture
def single(monkeypatch):
    monkeypatch.setattr(m, "schedule", lambda: iter([("motor", 0, 0)]))
    return Game(), json.loads(Path("configs/rivals.json").read_bytes())


def test_credits_use_measured_diagnosis_and_one_command_per_machine(single, tmp_path):
    [(question, row)] = list(m.examples(*single))
    assert row["best"] == "006000059000000000"
    assert row["scores"] == {"006000059000000000": 0.5, "006000000000000000": 0.0}
    assert row["observations"][1]["representative"] == row["best"]
    assert row["observations"][1]["code"].startswith("005")
    assert row["observations"][1]["command"].startswith("006")
    stats = m.labels.write(tmp_path, [(question, row)], 0.25)
    assert stats["counts"]["supervised"] == stats["counts"]["preferences"] == 1
    assert (
        json.loads((tmp_path / "preferences.jsonl").read_bytes())["rejected"][0]["content"]
        == row["hold"]
    )


def test_repeated_measurements_count_once_and_use_conservative_margins(single, tmp_path):
    [(question, row)] = list(m.examples(*single))
    again = copy.deepcopy(row["observations"])
    for obs in again:
        obs["id"] = "known.000.00"
        if obs["command"] != row["hold"]:
            obs["grade"] = 0.25
    group = dict(
        decisions=["motor.000.00", "known.000.00"], observations=row["observations"] + again
    )
    record = m.rank(question, group)
    assert record["scores"][record["best"]] == 0.375
    assert record["score_ranges"][record["best"]] == [0.25, 0.5]
    info = m.labels.write(tmp_path, [(question, record)], 0.25)
    assert info["counts"]["supervised"] == info["counts"]["preferences"] == 0
    assert len(json.loads((tmp_path / "measurements.jsonl").read_bytes())["observations"]) == 10
    again[1]["grade"] = 0.75
    with pytest.raises(ValueError, match="Conflicting"):
        m.rank(question, group)


def test_first_failure_and_ties():
    rows = {
        i: dict(status="completed", failures=failures)
        for i, failures in enumerate([["settled", "support"], ["throughput"], ["phase"], []])
    }
    assert m.diagnosis(rows) == 6
    rows[3]["status"] = "slipped"
    assert m.diagnosis(rows) == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("driver_start", 2),
        ("candidate", 1),
        ("case", "cold_forward"),
        ("requested_steps", 134400),
        ("dt_ps", 0.005),
        ("scale", 0.99),
        ("torque_pn_nm", -462.5),
        ("failures", []),
        ("status", "notmeasured"),
        ("id", "live.0000"),
        ("clock", 2),
        ("credit", 0.4),
    ],
)
def test_refuse_wrong_launch(single, field, value):
    source, cfg = single
    source.trials[0][field] = value
    with pytest.raises(ValueError):
        list(m.examples(source, cfg))


@pytest.mark.parametrize(
    "error",
    [
        "missing",
        "extra",
        "code",
        "build",
        "label",
        "diagnosis",
        "choice",
        "work",
        "step",
        "grade",
        "menu",
    ],
)
def test_reject_wrong_association_or_labels(single, error):
    db, cfg = single
    if error == "missing":
        db.trials.pop()
    if error == "extra":
        db.replies.append(db.replies[0])
    if error == "code":
        db.replies[0]["code"] = "005000056001000000"
    if error == "build":
        db.replies[0]["build"]["span"] = 80.0
    if error == "label":
        db.replies[0]["correct_diagnosis"] = True
    if error == "diagnosis":
        db.d["diagnosis"] = 7
    if error == "choice":
        db.d["choice"] = 0
    if error == "work":
        db.trials[4]["load_work_ev"] = 0.1
    if error == "step":
        db.d["round"] = 1
    if error == "grade":
        db.replies[0]["grade"] = 0.1
    if error == "menu":
        db.d["prompt"] = "other"
    with pytest.raises(ValueError):
        list(m.examples(db, cfg))


def test_source_matches_the_public_guide_before_use(tmp_path):
    root = tmp_path / "other"
    root.mkdir()
    (root / "manifest.json").write_text("{}")
    dest = tmp_path / "out"
    args = cli.parser().parse_args(["repair-set", str(root), str(dest), "--torque"])
    with pytest.raises(ValueError, match="manifest SHA"):
        cli.run(args)
    assert not dest.exists()
    with pytest.raises(SystemExit):
        cli.parser().parse_args(
            ["repair-set", str(root), str(dest), "--torque", "--with-self-play"]
        )


def test_optional_public_data(tmp_path):
    root = Path("artifacts/experiments") / m.NAME
    if not (root / "manifest.json").is_file():
        pytest.skip("Download Motor League for the full comparison")
    summary = m.build(root, tmp_path / "examples")
    assert summary == json.loads(Path("reports/motor-lessons.json").read_bytes())
    assert summary["parent"] == guide.read()["editions"][m.NAME]["manifest"]
    assert summary["counts"] == dict(
        decisions=852,
        prompts=826,
        supervised=396,
        preferences=592,
        hold_preferred=196,
        hold_rejected=173,
    )
    audit = tmp_path / "examples" / "measurements.jsonl"
    rows = [json.loads(line) for line in audit.read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == 826
    assert sum(len(r["scores"]) for r in rows) == 3847
    assert sum(len(r["decisions"]) > 1 for r in rows) == 26
    observations = [obs for r in rows for obs in r["observations"]]
    assert len(observations) == len({(obs["id"], obs["candidate"]) for obs in observations}) == 4260
    assert sum(obs["code"] != obs["command"] for obs in observations if obs["candidate"]) == 1323
    spreads = [b - a for r in rows for a, b in r["score_ranges"].values()]
    assert sum(width > 0 for width in spreads) == 7
    assert max(spreads) < 2.5e-9
