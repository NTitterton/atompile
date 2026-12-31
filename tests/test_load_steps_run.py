"""Use known signed force records for a synthetic interpolation and final release."""

from copy import deepcopy
from pathlib import Path

import pytest

from scripts.workshop import load_steps as runner

t = runner.test


def test_protocol():
    assert runner.digest(runner.CFG) == t.PIN
    spec = runner.study.read(runner.CFG)
    t.validate(spec)
    for k, v in spec["sources"].items():
        assert runner.digest(Path(k)) == v
    assert [round(1070 * k / 25) * 5 for k in range(1, 6)] == spec["increments"]["fifth"]
    spec["increments"]["half"][0] += 5
    with pytest.raises(ValueError):
        t.validate(spec)


def reference():
    rows = runner.op.archive(runner.original.RAW, None, False)
    settings = runner.original.settings()
    return rows, settings["limits"], settings["fields"]


def interpolation(row, pace):
    """Give every partial state a scaled displacement, preserving the real final state."""
    all_axes = {}
    for tag, entry in row["loads"].items():
        offset = 0.0
        points = []
        for n in t.STEPS[pace]:
            label = n if tag[-1] == "+" else -n
            step = deepcopy(entry)
            release = step.pop("release")
            r, a = step["record"], step["audit"]
            k = n / t.FINAL
            r["nominal_pN_nm"] = label
            r["shift"] *= k
            a["shift"] *= k
            a["work_eV"] *= k * k
            a["readings_mdeg"] = [k * x for x in a["readings_mdeg"]]
            points.append(dict(load=label, change=r["shift"] - offset, entry=step))
            offset = r["shift"]
        all_axes[tag] = dict(points=points, release=release)
    return dict(wheel=t.GEARS[2], pace=pace, protocol=t.PIN, zero=row["zero"], directions=all_axes)


@pytest.mark.parametrize("pace", list(t.STEPS))
def test_recover_full_twist(pace):
    rows, limits, fields = reference()
    name = t.GEARS[2]
    ref = rows[name]
    observation = runner.study.read(runner.original.OUT)["results"][name]
    profile = dict(estimates={k: dict(deflection_mdeg=40.0) for k in t.TAGS})
    raw = interpolation(ref, pace)

    def verify(row):
        return t.evaluate(row, name, pace, ref["zero"], profile, fields, limits)

    got = verify(raw)
    for k, r in got.items():
        original = observation["directions"][k]
        assert r["along_mdeg"] == original["along_mdeg"]
        assert r["returns"] == original["returns"] and r["passed"] == original["passed"]
        assert len(r["readings"]) == len(t.STEPS[pace])
        assert r["readings"][0]["along_mdeg"] == pytest.approx(
            original["along_mdeg"] * t.STEPS[pace][0] / t.FINAL
        )
    assert t.summarize(got, observation["directions"])["successes"] == 6
    for issue in ("shift", "missing", "release", "work", "zero", "pace", "order"):
        item = deepcopy(raw)
        axis = item["directions"]["26+"]
        last = axis["points"][-1]
        if issue == "shift":
            last["change"] = last["entry"]["record"]["shift"]
        elif issue == "missing":
            axis["points"].pop()
        elif issue == "release":
            axis["release"] = None
        elif issue == "work":
            last["entry"]["audit"]["work_eV"] += 1
        elif issue == "zero":
            item["zero"]["failure"] = "other"
        elif issue == "pace":
            item["pace"] = "different"
        else:
            axis["points"].reverse()
        with pytest.raises(ValueError):
            verify(item)


def test_unresolved_case():
    rows, limits, fields = reference()
    target = deepcopy(rows[t.PRIMARY]["loads"]["37+"])
    target.pop("release")
    assert t.state(target, 1070, limits)[0] == "unresolved"
    assert t.state(rows[t.GEARS[-1]]["loads"]["26+"], 1070, limits) == ("stopped", None)
    axis = interpolation(rows[t.GEARS[2]], "half")["directions"]["37+"]
    first = axis["points"][0]["change"]
    axis["points"][-1].update(entry=target, change=target["record"]["shift"] - first)
    axis["release"] = None
    result = t.signed(axis, "half", "37+", None, fields["37"], limits)
    assert not result["passed"] and result["status"] == "unresolved"
    assert result["readings"][0]["along_mdeg"] and result["along_mdeg"] is None


def test_archive():
    if not runner.OUT.is_file():
        pytest.skip("Waiting for the two physical step traversals")
    report = runner.study.read(runner.OUT)
    assert runner.digest(runner.RAW) == report["raw"]
    assert report["states"] == report["repeated"] <= 296
    if not runner.study.f.parts.REFERENCE.is_file():
        pytest.skip("Need original CAD to recheck the fixture")
    _, info, refs, baseline = runner.inputs()
    raw = runner.op.archive(runner.RAW, None, False)
    for name in t.GEARS:
        for pace in t.STEPS:
            entry = raw[runner.key(name, pace)]
            grade = t.evaluate(
                entry,
                name,
                pace,
                refs[name]["zero"],
                info["profiles"][name],
                info["fields"],
                info["limits"],
            )
            assert grade == report["results"][name][pace]
    assert report["decision"] == t.grade(report["results"], baseline)
