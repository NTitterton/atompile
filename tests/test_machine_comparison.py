"""Recover paired scores directly from the small public panels and work tables."""

import json
from pathlib import Path

import pyarrow as pa
import pytest

from atompile import cli
from atompile import comparison as c


class Records:
    """In-memory test with shuffled candidates, method aliases and disjoint success."""

    def __init__(self, *, live=False):
        stage = "live" if live else "refine"
        self.split = "editor" if live else "test"
        self.rows = dict(panels=[], measurements=[], members=[])
        for i in range(c.COUNTS[stage]):
            name = f"{stage}.{i:04}"
            for arm in ("motor", "sft", "speed", "opening"):
                self.rows["members"].append(
                    dict(id=name, arm=arm, lane=0, candidate=int(arm in ("speed", "sft")))
                )
            for j in range(2):
                # Each machine has two successes and two failures, with no overlap.
                self.rows["panels"].append(
                    dict(
                        id=name,
                        installation={"start": i},
                        build={"id": j + (2 * (i % 6) if live else 0)},
                        passed=2,
                        grade=0.25,
                        candidate=j,
                    )
                )
                for k, case in enumerate(c.CASES):
                    ok = k // 2 == j
                    self.rows["measurements"].append(
                        dict(
                            id=name,
                            candidate=j,
                            case=case,
                            admissible=ok,
                            credit=float(ok),
                            positive_work_ev=6.0,
                            delta_energy_ev=-2.0,
                            load_work_ev=6.0,
                            ideal_work_ev=5.0,
                        )
                    )

    def batches(self, key, split, *, columns):
        assert split == self.split
        table = pa.Table.from_pylist(self.rows[key][::-1])
        if columns is not None:
            table = table.select(columns)
        yield from table.to_batches(23)


def test_torque_credit_differs_from_transfer():
    starts = {
        k: dict(
            admissible=True,
            credit=1.0,
            load_work_ev=3.0,
            positive_work_ev=5.0,
            delta_energy_ev=-1.0,
            ideal_work_ev=2.0,
        )
        for k in c.CASES
    }
    assert c.recover({"passed": 4}, starts, True)[0] == (True, 1.0, 3.0, 6.0)
    with pytest.raises(ValueError, match="Credit disagrees"):
        c.recover({"passed": 4}, starts, False)
    for row in starts.values():
        row.update(credit=0.5)
    assert c.recover({"passed": 4, "score": 0.5}, starts, False)[0][1] == 0.5
    starts[c.CASES[2]]["positive_work_ev"] = None
    with pytest.raises(ValueError, match="energy"):
        c.recover({"passed": 4}, starts, False)


@pytest.mark.parametrize("live", [False, True])
def test_roles_and_disjoint_passes(live, capsys):
    panel = "live" if live else "refine"
    db = Records(live=live)
    roles = c.read(db, "motor-league", panel)
    assert roles["motor"] == roles["opening"]
    assert roles["motor"] != roles["sft"]
    answer = c.summarize("motor-league", panel, roles)
    assert answer["shared"] == dict(starts=0, left=None, right=None)
    assert answer["right"] == ("sft" if live else "speed")
    assert answer["estimates"]["score"]["left"] == 0.25
    assert answer["estimates"]["complete"]["left"] == 0
    assert answer["by_start"]["warm_forward"] == [c.COUNTS[panel], 0]
    assert answer["primary"] is None
    c.show(answer)
    output = capsys.readouterr().out
    assert "0 starts both passed" in output and "eV supplied" not in output
    with pytest.raises(ValueError, match="distinct names"):
        c.summarize("motor-league", panel, roles, "unused", "opening")


def test_live_bootstrap_preserves_opening_counts():
    # Within each opening the score gap is constant. An unstratified bootstrap
    # would spuriously broaden the interval by changing the opening mixture.
    roles = c.read(Records(live=True), "motor-league", "live")
    for i in range(0, 96, 6):
        roles["motor"][i] = [(True, 1.0, 1.0, 1.0)] * 4
    result = c.summarize("motor-league", "live", roles)
    assert result["estimates"]["complete"]["interval"] == pytest.approx([1 / 6, 1 / 6])
    db = Records(live=True)
    db.rows["panels"][-2]["build"] = {"id": 99}
    with pytest.raises(ValueError, match="balanced cycle"):
        c.read(db, "motor-league", "live")


@pytest.mark.parametrize(
    "damage",
    ["request", "machine", "duplicate", "missing", "grade", "failure", "member", "lane", "case"],
)
def test_invalid_comparison(damage):
    db = Records()
    p, m, a = (db.rows[k] for k in ("panels", "measurements", "members"))
    if damage == "request":
        p[-1]["installation"]["start"] += 1
    elif damage == "machine":
        p[-1]["build"]["id"] += 1
    elif damage == "duplicate":
        m.append(m[0])
    elif damage == "missing":
        del m[-1]
    elif damage == "grade":
        p[-1]["grade"] += 0.01
    elif damage == "failure":
        m[2]["credit"] = 0.001
    elif damage == "member":
        del a[-1]
    elif damage == "lane":
        a[-1]["lane"] = 2
    else:
        m[-1]["case"] = "cold"
    with pytest.raises(ValueError):
        c.read(db, "motor-league", "refine")


def test_no_implicit_download(monkeypatch, tmp_path):
    monkeypatch.setattr(c.tables, "obtain", lambda *a, **k: pytest.fail("Implicit download"))

    def command(*args):
        cli.run(cli.parser().parse_args(["compare", *args, "--root", str(tmp_path)]))

    with pytest.raises(ValueError, match="--download"):
        command("fixed-gears")
    with pytest.raises(ValueError, match="live"):
        command("fixed-torque", "--panel", "live", "--download")
    with pytest.raises(ValueError, match="published"):
        command("other", "--download")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "name,source",
    [
        ("fixed-gears", "permanent"),
        ("fixed-torque", "fixed-torque"),
        ("designer-control", "designer-control"),
        ("motor-league", "motor-comparison"),
    ],
)
def test_optional_full_release(name, source, capsys):
    root = Path("artifacts/experiments")
    if name not in c.guide.read()["editions"] or not (root / name / "manifest.json").is_file():
        pytest.skip("Install the optional public comparison tables")
    reference = json.loads(Path(f"reports/{source}.json").read_bytes())
    for panel in (
        ["test", "refine", "endurance", "live"]
        if name == "motor-league"
        else ["test", "refine", "endurance"]
    ):
        args = cli.parser().parse_args(
            ["compare", name, "--panel", panel, "--root", str(root), "--json"]
        )
        cli.run(args)
        result = json.loads(capsys.readouterr().out)
        if panel == "live":
            data = json.loads(Path("reports/motor-repairs.json").read_bytes())["fine"]
        else:
            data = reference["panels"][panel]
        comparison = data["paired"][result["left"] + "-" + result["right"]]
        for metric in ("complete", "pass_rate", "mean_credit", "score"):
            if name == "fixed-torque" and metric == "score":
                continue
            actual = result["estimates"][metric]
            key = (
                "credit"
                if metric == "mean_credit" and name in ("fixed-torque", "motor-league")
                else metric
            )
            for field in ("left", "right", "delta", "interval"):
                assert actual[field] == pytest.approx(comparison[key][field], abs=1e-12)
        common = comparison["common"]
        assert result["shared"]["starts"] == common.get("starts", common.get("observations"))
        if result["shared"]["starts"]:
            for k in ("left", "right"):
                assert result["shared"][k]["fraction"] == pytest.approx(
                    common[k]["fraction"], abs=1e-12
                )
