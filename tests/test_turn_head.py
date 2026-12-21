"""Exercise exactly the archived GPT-OSS states, including the standard LoRA layout."""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from nanollm.gears import turn_exam as exam
from nanollm.gears import turn_head as heads


def test_frozen_decisions_no_direct_grades(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    pack = importlib.import_module("export_turn_heads")
    for name in heads.WEIGHTS:
        pack.process(name, True)


def test_legal_mass_and_conditional_choice():
    # Total legal weight 6. Total weight of unlisted tokens 4.
    data = {
        "native": np.log(np.array([[1.0, 2.0, 3.0]], dtype=np.float32)),
        "other_log_z": np.log(np.array([4.0])),
    }
    p, m = heads.probabilities(data, [])
    np.testing.assert_allclose(p, [[1 / 6, 2 / 6, 3 / 6]], rtol=1e-7)
    np.testing.assert_allclose(m, [0.6], rtol=1e-7)
    for t in [-1.0, 1.01, np.inf, np.nan]:
        with pytest.raises(ValueError):
            heads.probabilities(data, [], t)


def test_strength_zero_and_ensemble():
    rows = exam.questions()
    models, key = heads.select("short.league")
    assert len(models) == 3 and key == heads.WEIGHTS["short"]
    states = heads.states_for(rows)
    x = {k: v[:10] for k, v in states.items()}
    base, mass = heads.probabilities(x, [])
    same, m = heads.probabilities(x, models, 0.0)
    np.testing.assert_allclose(base, same, rtol=1e-14)
    np.testing.assert_allclose(mass, m, rtol=1e-14)
    p, m = heads.probabilities(x, models)
    assert p.shape == (10, 75) and not np.array_equal(p, base)
    np.testing.assert_allclose(p.sum(1), 1.0)
    assert ((m >= 0) & (m <= 1)).all()
    for label, seed in [("unknown", None), ("base", 617), ("short.sft", 9)]:
        with pytest.raises(ValueError):
            heads.select(label, seed)


def test_replay_peft_reject_other_rows(tmp_path):
    head = heads.select("short.league", 617)[0][0]
    cfg = dict(
        base_model_name_or_path="openai/gpt-oss-120b",
        revision=heads.REVISION,
        peft_type="LORA",
        task_type="CAUSAL_LM",
        r=64,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        inference_mode=True,
        fan_in_fan_out=False,
        target_modules=["lm_head"],
    )
    path = tmp_path / "adapter_config.json"
    path.write_text(json.dumps(cfg))
    ids = heads.tokens()
    b = np.zeros((heads.VOCAB, heads.RANK), np.float32)
    b[ids] = head.b
    a = head.a * np.float32(head.scale)
    target = tmp_path / "adapter_model.safetensors"
    tensors = {
        f"base_model.model.lm_head.lora_{key}.weight": x
        for key, x in zip(("A", "B"), (a, b), strict=True)
    }
    save_file(tensors, target)
    recovered, _ = heads.peft(tmp_path)
    states = heads.states_for(exam.questions())
    p, _ = heads.probabilities(states, [head])
    portable, _ = heads.probabilities(states, [recovered])
    np.testing.assert_allclose(p, portable, atol=2e-6, rtol=0)
    assert np.array_equal(p.argmax(-1), portable.argmax(-1))
    b[0, 0] = 1.0
    save_file(tensors, target)
    with pytest.raises(ValueError, match="outside"):
        heads.peft(tmp_path)
    path.write_text(json.dumps(dict(cfg, target_modules=["q_proj"])))
    with pytest.raises(ValueError, match="lm_head"):
        heads.peft(tmp_path)
    path.write_text(json.dumps(cfg))
    target.write_bytes(b"bad")
    with pytest.raises(ValueError):
        heads.peft(tmp_path)


def test_cli_keeps_new_files_and_prompt_positions(tmp_path, capsys):
    file = tmp_path / "answers.json"
    p = argparse.ArgumentParser()
    exam.configure(p)
    args = p.parse_args(
        [
            "replay",
            "--policy",
            "log.league",
            "--index",
            "3",
            "--top",
            "75",
            "--json",
            "--out",
            str(file),
        ]
    )
    exam.run(args)
    record = json.loads(capsys.readouterr().out)
    q = exam.questions()[2]
    ranks = record["ranked"]
    assert q["prompt"] == record["prompt"] and record["id"] == q["id"]
    assert ranks[0]["code"] == "101" and ranks[0]["span_angstrom"] == pytest.approx(141.8)
    assert ranks[0]["clock"] == 1 and len(ranks) == 75
    assert sum(r["probability"] for r in ranks) == pytest.approx(1.0)
    answers = json.loads(file.read_bytes())
    assert len(answers) == 960 and answers[q["id"]] == "101"
    with pytest.raises(FileExistsError):
        exam.run(args)
    for options in (["--index", "0"], ["--seed", "617"], ["--top", "76"], ["--strength", "0.5"]):
        with pytest.raises(ValueError):
            exam.run(p.parse_args(["replay", *options]))
