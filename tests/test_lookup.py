"""The deployable CPU control must preserve the predeclared 16-action ranking."""

import gzip
import runpy
import shutil
from pathlib import Path

import pytest

from atompile import resources
from nanollm import cli
from nanollm.gears.tournament import fingerprint
from nanollm.library import design, lookup, physical
from nanollm.synthesis.design import validate

BRIEF = Path("examples/briefs/lookup.json")


@pytest.mark.parametrize("layout", ["source", "wheel", "private"])
def test_notice_in_each_installation(layout, tmp_path):
    root = tmp_path / "project"
    modules = root / "src" if layout == "source" else root
    package = modules / "atompile"
    package.mkdir(parents=True)
    inputs = package / "_assets" if layout == "wheel" else root
    inputs.mkdir(exist_ok=True)
    reader = package / "resources.py"
    shutil.copyfile(resources.__file__, reader)
    result = runpy.run_path(str(reader))
    assert result["MOORE_NOTICE"] == inputs / "third_party/Diamond_Machine_Parts.LICENSE"
    assert result["MOTOR_LOOKUP"] == inputs / "weights/gear-motor-lookup.json.gz"


def test_lookup_reproduces_all_128_actions():
    model = lookup.Lookup()
    motor = lookup.Lookup(powered=True)
    assert model.archive == motor.archive
    assert model.model.values.keys() == motor.model.values.keys()
    assert len(model.model.values) == 6912
    records = physical.read(Path("reports/library-neighbors.json"))["decisions"]
    requests = physical.operating_tests(
        physical.read(physical.PLAN), physical.read(physical.PREVIOUS)
    )
    torque = physical.read(Path("reports/motor-fit/neighbors.json"))["actions"]
    assert len(requests) == 128
    for req, row, sealed in zip(requests, records, torque, strict=True):
        assert fingerprint(req.record()) == row["request_id"]
        answer = model.rank(req)
        assert row["request_id"] == sealed["request_id"]
        assert row["neighbors"] == sealed["speed_lookup"]
        assert sealed["neighbors"] == answer["neighbor_ids"]
        powered = motor.rank(req)
        assert sealed["neighbors"] == powered["neighbor_ids"]
        assert sealed["motor_lookup"] == powered["ranked"][0]["library_index"]
        assert powered["trained_motor"] and not answer["trained_motor"]
        assert len(set(answer["neighbor_ids"])) == 8
        assert row["request_id"] not in answer["neighbor_ids"]
        assert row["neighbors"] == answer["ranked"][0]["library_index"]
        assert {r["library_index"] for r in answer["ranked"]} == set(range(16))
        scores = [r["training_utility"] for r in answer["ranked"]]
        assert scores == sorted(scores, reverse=True)


def test_lookup_input_and_ties(tmp_path):
    model = lookup.Lookup()
    assert set(model.source) == {
        "library.json",
        "library_prompts-train.parquet",
        "library_scores-train.parquet",
    }
    spec = physical.read(BRIEF)
    r = validate(spec)
    d = model.rank(r)
    assert d["ranked"][0]["program"] == [38, 2, 5, 0, 6]
    for key in d["neighbor_ids"]:
        model.model.values[key] = (0.0,) * 16
    assert [x["library_index"] for x in model.rank(r)["ranked"]] == list(range(16))
    with pytest.raises(ValueError, match="6 and 10"):
        model.rank(validate(dict(spec, support=8)))
    with pytest.raises(ValueError, match="lookup"):
        design.compose(spec, tmp_path / "out", lookup=model, recorded=Path("recording"))
    changed = tmp_path / "changed.gz"
    changed.write_bytes(gzip.compress(b"[]"))
    with pytest.raises(ValueError, match="changed"):
        lookup.Lookup(changed)
    with pytest.raises(ValueError, match="changed"):
        lookup.Lookup(resources.GEAR_LOOKUP, powered=True)
    with pytest.raises(ValueError, match="changed"):
        lookup.Lookup(resources.MOTOR_LOOKUP)


def test_motor_scores_and_drive_are_independent(tmp_path, monkeypatch):
    model = lookup.Lookup(powered=True)
    assert set(model.source) == {
        "library.json",
        "powered_prompts-train.parquet",
        "powered_scores-train.parquet",
    }
    spec = physical.read(BRIEF)
    answer = model.rank(validate(spec))
    assert answer["ranked"][0]["program"] == [57, 24, 6, 0, 12]
    assert answer["lookup_sha256"] == lookup.MOTOR_SHA256
    parser = cli.parser()
    options = ["compose", str(BRIEF), str(tmp_path / "run")]
    with pytest.raises(SystemExit):
        parser.parse_args([*options, "--neighbors", "--motor-neighbors"])

    class Compiled(Exception):
        pass

    compiled = []

    def kernels(path, *, motor):
        compiled.append(motor)
        raise Compiled

    monkeypatch.setattr(lookup.demo, "kernels", kernels)
    for flags in (
        ["--neighbors"],
        ["--motor-neighbors"],
        ["--neighbors", "--motor"],
        ["--motor-neighbors", "--fixed-speed"],
    ):
        with pytest.raises(Compiled):
            cli.run(parser.parse_args([*options, *flags]))
    assert compiled == [False, True, True, False]
    assert not list(tmp_path.iterdir())


def test_portable_selection_and_private_build(tmp_path, monkeypatch):
    dest = tmp_path / "design"
    options = ["compose", str(BRIEF), str(dest), "--neighbors", "--motor"]
    parser = cli.parser()
    with pytest.raises(SystemExit):
        parser.parse_args([*options, "--adapter", "model"])
    with pytest.raises(ValueError, match="record-to"):
        cli.run(parser.parse_args([*options, "--record-to", "recordings"]))
    monkeypatch.setenv("CC", str(tmp_path / "missing-compiler"))
    with pytest.raises(RuntimeError, match="C11"):
        cli.run(parser.parse_args(options))
    assert not list(tmp_path.iterdir())
    dest.mkdir()
    with pytest.raises(FileExistsError):
        cli.run(parser.parse_args(options))


def test_torque_control_counts_each_original_challenge_once():
    metrics = runpy.run_path("scripts/motor_neighbors.py")["metrics"]
    good = dict(admissible=True, credit=0.8, delivery_fraction=0.75)
    bad = dict(admissible=False, credit=0.0, delivery_fraction=0.96)
    group = {0: good, 1: bad, 2: good, 3: bad}
    assert metrics(group, [0, 1, 2, 3]) == {
        "credit": 0.4,
        "passed": 0.5,
        "all_pass": 0.0,
        "delivery": 0.375,
    }
    with pytest.raises(ValueError, match="challenges"):
        metrics(group, [0, 1, 2])
    group[1] = dict(bad, credit=0.9)
    with pytest.raises(ValueError, match="failure credit"):
        metrics(group, [0, 1, 2, 3])
