import argparse
import math
import shutil
from pathlib import Path

import pytest

from atompile.fetch import atomic_json
from nanollm import commands, replay
from nanollm.gears import installed, kinetic, parts, retrofit, transfer
from nanollm.revision import pipeline

REQUEST = Path("examples/retrofit/h16-s16/request.json")
BRIEF = transfer.read(REQUEST)["brief"]


def failed(*args, **kwargs):
    return dict(
        status="unseated",
        reason="No initial collision-free mesh",
        steps=0,
        admissible=False,
        accurate=False,
        utility=-1.0,
    )


def example_model(task, req, prompt, menus, role):
    """A synthetic token distribution for plumbing tests, unrelated to the learned weights."""
    return dict(
        format="single-observation-v1",
        task=task,
        request=req,
        prompt=prompt,
        fields=[
            dict(
                codes=list(menu),
                logp=[-math.log(len(menu))] * len(menu),
                mass=0.01,
                top_is_legal=False,
            )
            for menu in menus
        ],
        model="fake",
        revision="1",
        adapter_sha256=role,
        weights_sha256=role,
    )


def test_placement_feedback_retains_failure_reason_and_legal_codes():
    b = pipeline.spec(dict(BRIEF, support=24))
    c = kinetic.OFFSETS.shape[1]
    points = [pipeline.episode.CENTER, *[i for i in range(c) if i != pipeline.episode.CENTER]]
    rows = {str(j): failed() for j in points}
    result = pipeline.stress_reading(b, "110", rows)
    assert result["robust"] == -1.0
    assert result["failure"] == "blocked" and result["passed"] == 0
    with pytest.raises(ValueError, match="failure"):
        pipeline.state(dict(failed(), reason="fake"))
    with pytest.raises(ValueError, match="nominal"):
        pipeline.stress_reading(b, "110", {str(j): failed() for j in range(c)})
    with pytest.raises(ValueError, match="24 nN"):
        pipeline.spec(dict(BRIEF, support=25))


def test_three_new_edits_never_remeasure_intact():
    menus = ((0, 1, 2), (0, 1, 2))
    top = [dict(logp=[-1, -1, -1]), dict(logp=[-1, -1, -1])]
    assert installed.additional(top, menus) == [[0, 1], [0, 2], [1, 0]]
    top[0]["logp"][0] = -9
    assert installed.additional(top, menus) == [[1, 0], [1, 1], [1, 2]]


def test_engineer_requires_one_source(tmp_path):
    parser = commands.configure(argparse.ArgumentParser(), "engineer")
    args = parser.parse_args(["brief", str(tmp_path), "--recorded", "folder"])
    assert args.cmd == "engineer" and args.workers == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["brief", "out", "--models", "a", "--recorded", "b"])
    with pytest.raises(ValueError, match="designer"):
        pipeline.build(BRIEF, tmp_path / "test")


@pytest.mark.skipif(not parts.REFERENCE.is_file(), reason="Need Moore CAD archive")
def test_registered_assembly_after_live_revisions(tmp_path, monkeypatch):
    monkeypatch.setattr(retrofit, "engagement", lambda *a: failed()["reason"])
    monkeypatch.setattr(retrofit.tandem, "evaluate", failed)

    class Fake:
        root = tmp_path

        def __getitem__(self, key):
            return key

    def record(role, task, req, prompt, menus, adapter, target):
        data = example_model(task, req, prompt, menus, role)
        atomic_json(target, dict(sha256=replay.fingerprint(data), observations=data))
        return replay.Recorded(data, task, req)

    monkeypatch.setattr(replay, "record", record)
    pytest.importorskip("torch")
    root = tmp_path / "original"
    report = pipeline.build(BRIEF, root, session=Fake())
    assert report["result"]["passed"] == 0
    assert report["result"]["cuts"] == [0, 0]
    assert [r["code"] for r in report["feedback"]] == list(pipeline.GEAR_ACTIONS[:5])
    calls = root / "recordings"
    assert len(list(calls.glob("*.json"))) == 6
    assert pipeline.build(BRIEF, tmp_path / "copy", recorded=calls) == report
    with pytest.raises(FileExistsError):
        pipeline.build(BRIEF, root, recorded=calls)
    with pytest.raises(ValueError, match="different request"):
        pipeline.build(dict(BRIEF, support=8), tmp_path / "changed", recorded=calls)
    assert not (tmp_path / "changed").exists()
    shutil.copyfile(calls / "call-4.json", calls / "call-3.json")
    with pytest.raises(ValueError, match="recording"):
        pipeline.check(root)
    with pytest.raises(ValueError, match="different request"):
        pipeline.build(BRIEF, tmp_path / "changed", recorded=calls)
    assert not (tmp_path / "changed").exists()


@pytest.mark.skipif(
    not parts.REFERENCE.is_file() or not parts.LIBRARY.is_file(), reason="Native CAD simulator"
)
def test_nominal_station_independent_of_motion_table(monkeypatch):
    b = pipeline.spec(BRIEF)
    base, reference = pipeline.initial(b)
    assert pipeline.initial(b, reference)[0] == base
    assert pipeline.fingerprint(base) == transfer.read(REQUEST)["id"]
    with pytest.raises(ValueError, match="Invalid or repeated"):
        pipeline.steps(b, lambda *a: "999")
