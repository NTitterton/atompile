"""The two prepared gears use the same pulse and their own measured starting zeros."""

import os
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import conditioned_rim as a


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import conditioned_rim

    return conditioned_rim


def test_source(lab):
    plan, prior, zeros = lab.inputs()
    assert set(zeros) == set(a.PAIR)
    for name in a.PAIR:
        release = prior[name]["loads"][a.PULSE]["release"]
        assert zeros[name] == dict(release["record"], shift=0.0, max_departure_A=0.0)
        assert zeros[name]["state_sha256"] != prior[name]["zero"]["record"]["state_sha256"]
    prior[a.PAIR[1]]["loads"][a.PULSE]["release"] = prior[a.PAIR[1]]["loads"]["04.1000"]["release"]
    with pytest.raises(ValueError, match="intact"):
        a.prepare(prior, plan["limits"])
    with pytest.raises(ValueError, match="Incomplete"):
        a.prepare({}, plan["limits"])


def test_rank():
    def angle(x):
        return dict(tests=2, valid=2, returns=2, minimum_mdeg=x - 1, worst_mdeg=x)

    holds = {a.PAIR[0]: angle(38), a.PAIR[1]: angle(42)}
    assert a.compare(holds) == dict(stiffer=a.PAIR[0], gap_mdeg=4)
    holds[a.PAIR[1]] = angle(38.005)
    assert a.compare(holds)["stiffer"] == "tie"
    holds[a.PAIR[1]] = angle(37)
    assert a.compare(holds)["stiffer"] == a.PAIR[1]
    for key in ("valid", "returns", "minimum_mdeg"):
        failed = deepcopy(holds)
        failed[a.PAIR[1]][key] = 0
        assert a.compare(failed) == dict(stiffer=None, gap_mdeg=None)
    with pytest.raises(ValueError):
        a.compare({})


def test_wrong_zero(lab):
    plan, prior, _ = lab.inputs()
    entries = {k: dict(prior[k], source=a.PULSE) for k in a.PAIR}
    with pytest.raises(ValueError, match="prepared state"):
        a.score(plan, prior, entries)
    entries.pop(a.PAIR[0])
    with pytest.raises(ValueError, match="Missing prepared"):
        a.score(plan, prior, entries)


def test_engine_replay(lab, tmp_path):
    source, engine = (os.getenv(k) for k in ("NANOLLM_OPPOSED", "NANOLLM_CONDITIONED"))
    if not source or not engine:
        pytest.skip("Needs the stored starting releases and shared LAMMPS build")
    plan, _, zeros = lab.inputs()
    m = lab.rig.Simulator.local()
    gears, _ = lab.original.drawings()
    for k in a.PAIR:
        folder = tmp_path / k
        folder.mkdir()
        row, data = lab.reference(
            Path(source) / "first" / k, folder, m, Path(engine), gears[k], zeros[k]
        )
        assert a.op.arc.point(row, 0, plan["limits"]) == "resolved"
        assert data.shape == (len(gears[k].atoms), 6)
        assert row["record"]["state_sha256"] == lab.digest(folder / "zero.bin")


def test_published(lab):
    if not lab.OUT.exists():
        pytest.skip("Waiting for new measurements")
    plan, prior, _ = lab.inputs()
    rows = lab.original.archive(lab.RAW, None, False)
    values = lab.report(plan, prior, rows)
    assert lab.original.encode(values) == lab.OUT.read_bytes()
    assert values["loaded"]["tests"] == 20
    assert set(values["comparisons"]) == set(a.op.GROUPS) | {"opposed"}
    assert len(values["control_change_mdeg"]) == 10
    rows[a.PAIR[0]]["source"] = "15.-1000"
    with pytest.raises(ValueError):
        lab.report(plan, prior, rows)
