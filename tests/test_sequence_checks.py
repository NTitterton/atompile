"""Start from the actual failed release and test restart constraints."""

from copy import deepcopy
from pathlib import Path

import pytest

from atompile import load_sequences as g


@pytest.fixture(scope="module")
def cases():
    import sys

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "path", [str(Path("scripts").resolve()), *sys.path])
        from workshop import load_sequences as job

        if not job.edits.PICKS.is_file():
            pytest.skip("Awaiting nomination")
        yield job, job.inputs()


def test_failed_return_still_starts_the_next_push(cases):
    job, data = cases
    plan, profiles, op, _, _, _, starts = data
    assert len(job.bodies(data)) == 5
    assert len(plan["order"]) == 6
    raw = job.op.archive(job.s.RAW, None, False)
    k = plan["gears"]["untreated"]
    v = raw["high"][k]
    ref = v["zero"]["record"]
    pulse = v["loads"]["04-"]
    step = {
        "level": "high",
        "axis": "04-",
        "from": ref["state_sha256"],
        "pulse": pulse,
        "drift": pulse["release"]["audit"]["unloaded"],
    }
    point, current = g.classify(ref, ref, step, "high", "04-", profiles[k], op)
    assert point["resolved"] and not point["local"] and not point["passed"]
    assert point["cumulative"]["max_A"] > 0.22
    assert current == starts[k] and current["state_sha256"] != ref["state_sha256"]
    bad = {**step, "drift": deepcopy(step["drift"])}
    bad["drift"]["H"]["peak"] += 1
    with pytest.raises(ValueError, match="coincide"):
        g.classify(ref, ref, bad, "high", "04-", profiles[k], op)
    with pytest.raises(ValueError, match="reset"):
        g.classify(ref, current, step, "high", "04-", profiles[k], op)


def test_resume_and_read_only_errors(cases, tmp_path):
    job, _ = cases
    root = tmp_path / "step"
    with pytest.raises(FileNotFoundError):
        job.ensure(root, None)
    record = job.ensure(root, lambda path: {"reply": "unchanged"})
    assert job.ensure(root, lambda path: pytest.fail("duplicated")) == record
    assert job.ensure(root, None) == record
    assert job.safe(root) == {"record.json"}
    (root / "link").symlink_to(root / "record.json")
    with pytest.raises(ValueError):
        job.safe(root)
    with pytest.raises(ValueError):
        job.ensure(root / "link", None)


def test_published_paths(cases):
    job, data = cases
    if not job.OUT.exists():
        pytest.skip("Need the completed paths")
    original = job.op.cycles.s.validate(job.OUT, job.digest(job.OUT))
    assert original["raw"] == job.digest(job.RAW)
    rows = job.op.archive(job.RAW, None, False)
    reference = job.baselines(data, original["prepared"], original["edited"])
    score = g.report(data[0], rows, data[1], data[2], reference)
    assert all(original[k] == v for k, v in score.items()) and score["requests"] == 288
    steps = rows["prepared"]["ascending"]["steps"]
    if len(steps) > 1:
        steps[1]["from"] = "0" * 64
        with pytest.raises(ValueError):
            g.report(data[0], rows, data[1], data[2], reference)
