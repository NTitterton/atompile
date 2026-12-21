"""User-facing adjustment commands accept one reading and preserve the measured setup."""

import math

import pytest

from atompile.fetch import atomic_json
from nanollm import replay
from nanollm.cli import parser
from nanollm.transmission import commission as trial
from nanollm.transmission import commission_design as deploy


def test_adjustment_inputs_and_hidden_state():
    src = trial.read(deploy.Path("examples/commission/motor.json"))
    expected = trial.windows(trial.plan(), "test")[0]
    assert all(expected[k] == v for k, v in src.items())
    c = deploy.installation(src)
    assert set(deploy.brief(c)) == {"version", "span", "axial", "load"}
    for change in (
        dict(start=32),
        dict(start=False),
        dict(axial=2.99),
        dict(load=0),
        dict(span=1.0),
        dict(load=1000.0),
        dict(scale=float("nan")),
        dict(extra=True),
    ):
        with pytest.raises(ValueError):
            deploy.installation(dict(src, **change))
    with pytest.raises(ValueError):
        deploy.installation({})


def test_manual_and_recorded(tmp_path):
    request = "examples/commission/motor.json"
    p = parser()
    args = p.parse_args(
        ["commission", request, str(tmp_path), "--code", "000", "--condition", "cold"]
    )
    c = deploy.installation(trial.read(args.request))
    assert args.condition == "cold"
    assert deploy.decision(tmp_path, args, c, "text")[0] == "000"
    assert trial.program(trial.plan(), c, "000") == [60, 0, 140.518902, 2.400001, 3]
    path = tmp_path / "test.json"
    field = dict(
        codes=list(trial.CODES),
        logp=[-math.log(len(trial.CODES))] * len(trial.CODES),
        mass=0.8,
        top_is_legal=True,
    )
    sample = dict(
        format="single-observation-v1",
        task="drive",
        request=deploy.brief(c),
        fields=[field],
        prompt="text",
        weights_sha256="x",
        adapter_sha256="y",
    )
    atomic_json(path, dict(sha256=replay.fingerprint(sample), observations=sample))
    args = p.parse_args(["commission", request, str(tmp_path), "--recorded", str(path)])
    answer, receipt = deploy.decision(tmp_path, args, c, "text")
    assert answer == "000" and receipt["source"] == "recorded"
    with pytest.raises(ValueError):
        deploy.decision(tmp_path, args, c, "changed")
    with pytest.raises(ValueError):
        deploy.decision(tmp_path, args, dict(c, load=1070), "text")


def test_refuse_reused_target(tmp_path):
    config = tmp_path / "source.json"
    args = parser().parse_args(["commission", str(config), str(tmp_path), "--code", "111"])
    with pytest.raises(ValueError):
        deploy.run(args)
