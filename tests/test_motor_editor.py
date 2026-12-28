"""Interoperability and tamper checks for a single motor-editing adapter."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from test_motor_live import reply
from test_repair_release import TOKENS

from atompile import integrity
from atompile.fetch import digest
from nanollm.rival import bench, steady
from nanollm.workshop import adapter
from nanollm.workshop import motor_editor as editor
from nanollm.workshop import motor_live as live
from nanollm.workshop import motor_publication as bundle


def test_one_step_motor_peft(tmp_path, monkeypatch):
    params = {k: torch.full(shape, 0.01) for k, shape in adapter.shapes().items()}
    frozen = tmp_path / "motor.safetensors"
    save_file(params, frozen)
    model = tmp_path / "model"
    base = adapter.write(model, {"motor": frozen}, TOKENS, layout=bundle.PATHS)
    files = {p.relative_to(model).as_posix() for p in model.rglob("*") if p.is_file()}
    assert len(files) == 3 and files <= integrity.head_files(integrity.MOTOR_EDIT)
    info = bundle.architecture(base)
    assert info["grammar"]["faults"][7] == "ratio_or_speed"
    assert base["grammar"]["faults"][7] == "ratio"
    models = {"motor": digest(frozen)}
    read = bundle.factors(model, info, models)
    assert all(torch.equal(t, read["motor"][k]) for k, t in params.items())
    with pytest.raises(ValueError, match="grammar"):
        bundle.factors(model, base, models)
    with pytest.raises(ValueError, match="Different compact"):
        bundle.factors(model, info, dict(motor="a" * 64))
    pytest.importorskip("peft")
    from transformers import GptOssConfig

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import hf_probe

    monkeypatch.setattr(bundle, "check_bundle", lambda folder, sha: (dict(sha256=sha), info, read))
    tok = SimpleNamespace(encode=lambda *args, **kw: TOKENS)
    policy = editor.MotorPolicy(hf_probe.skeleton(GptOssConfig()), tok, model, sha256="b" * 64)
    assert len(hf_probe.compare(policy.model, model)) == 10
    with pytest.raises(ValueError, match="fresh"):
        editor.MotorPolicy(policy.model, tok, model, sha256="b" * 64)


@pytest.fixture
def sample():
    # The standalone example is outside the 96 paired editor cases.
    row = json.loads(Path("reports/motor-example.json").read_bytes())
    request = json.loads(Path("examples/briefs/repair.json").read_bytes())
    model = json.loads(Path("reports/motor-repair-export.json").read_bytes())
    assert row["model"] == model["model"]["sha256"]
    start, stress = bench.request(request)
    assert start.program == row["opening"] and stress.vector == row["installation"]
    return start, stress, row


def test_example_and_base_reader_agree_on_action(sample):
    first, stress, row = sample
    assert row["prediction"]["code"] == "005000059000001000"
    assert row["diagnosis"] == 6
    build, draw, action, origin = steady.read_action(row)
    assert (build, draw, origin) == (first, stress, "recorded_greedy")
    result = bundle.check_response(row)
    assert action.apply(build).program == result["motor"]["build"] == [0, 59, 82.35, -0.25, 0]
    assert result["opening"]["passes"] == 0
    assert result["motor"]["passes"] == 3
    assert result["motor"]["score"] == pytest.approx(0.34686125750087005)
    assert result["motor"]["failures"] == [[], [], [], ["settled"]]
    for key, value in (("prompt", row["prompt"] + " "), ("proposed", row["opening"])):
        with pytest.raises(ValueError, match="input, diagnosis or edit"):
            bundle.check_response({**row, key: value})


def test_replay_one_real_launch_and_reject_replacement(sample):
    first, stress, row = sample
    records = copy.deepcopy(row["test"]["opening"])
    assert len(live.g.verify([records], [first], [stress], live.g.mode("test"))) == 1
    with pytest.raises(ValueError):
        live.g.verify([records], [first], [stress], live.g.mode("search"))
    result = editor.reply(reply(["case"], ["motor"]))
    assert result["code"] == "001000059001000000"
    with pytest.raises(ValueError):
        editor.reply(reply(["case", "case"], ["motor", "motor"]))


def test_verified_edit_includes_the_paired_machine(sample):
    p, stress, row = sample
    readings = row["observations"]
    raw = [r["result"] for r in readings]
    prompt = live.g.describe(p, stress, raw)
    data = dict(
        opening=p.program,
        installation=stress.vector,
        diagnosis=live.g.diagnosis(raw),
        prompt=prompt,
        observations=readings,
        prediction=editor.reply(reply([prompt], ["motor"])),
        proposed=p.program,
    )
    with pytest.raises(ValueError, match="edit"):
        bundle.check_response(data)
    invalid = dict(data, prediction=dict(data["prediction"], code="002000059001000000"))
    with pytest.raises(ValueError, match="greedy"):
        bundle.check_response(invalid)


def test_manual_edit_is_never_counted_as_a_model_response(sample):
    q, stress, row = sample
    rows = row["observations"]
    records = [r["result"] for r in rows]
    observed = dict(
        opening=q.program,
        installation=stress.vector,
        diagnosis=live.g.diagnosis(records),
        prompt=live.g.describe(q, stress, records),
        observations=rows,
        manual_edit="006000059005007000",
    )
    with pytest.raises(ValueError, match="model prediction"):
        bundle.check_response(observed)
    with pytest.raises(ValueError, match="manual"):
        bundle.check_response(dict(observed, prediction={}), manual=True)
