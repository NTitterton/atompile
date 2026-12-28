"""Interoperability and tamper checks for a single motor-editing adapter."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from test_motor_live import reply
from test_repair_release import TOKENS

from atompile import integrity
from atompile.fetch import digest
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


def test_replay_one_real_launch_and_reject_replacement():
    path = live.panels.ev.record_path(live.g.motor.ROOT / "test", 0)
    if not path.is_file():
        pytest.skip("Optional physical recordings")
    m = live.g.motor
    _, builds, conditions = m.plan("test")
    first = builds[0]
    stress = conditions[0]
    trials = m.league.restore(path)["measurements"]["trained"]
    # A fixture to exercise both 20 fs input and 5 fs scoring without a model.
    records = copy.deepcopy(trials)
    if all(r["result"]["admissible"] for r in trials):
        assert all(r["result"]["credit"] > 0 for r in trials)
    assert len(live.g.verify([records], [first], [stress], live.g.mode("test"))) == 1
    with pytest.raises(ValueError):
        live.g.verify([records], [first], [stress], live.g.mode("search"))
    result = editor.reply(reply(["case"], ["motor"]))
    assert result["code"] == "001000059001000000"
    with pytest.raises(ValueError):
        editor.reply(reply(["case", "case"], ["motor", "motor"]))


def test_verified_edit_includes_the_paired_machine():
    path = live.panels.ev.record_path(live.ROOT / "readings", 0)
    if not path.is_file():
        pytest.skip("Optional live torque inputs")
    row = live.league.restore(path)
    p = live.initial()[0]
    stress = live.panels.conditions("live")[0]
    readings = row["measurements"][0]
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


def test_manual_edit_is_never_counted_as_a_model_response():
    path = live.panels.ev.record_path(live.ROOT / "readings", 0)
    if not path.is_file():
        pytest.skip("Optional live motor inputs")
    rows = live.league.restore(path)["measurements"][0]
    q = live.initial()[0]
    stress = live.panels.conditions("live")[0]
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
