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


def test_expand_for_inference(tmp_path, capsys):
    directory = tmp_path / "peft"
    p = argparse.ArgumentParser()
    exam.configure(p)
    args = p.parse_args(
        [
            "expand",
            str(directory),
            "--policy",
            "short.league",
            "--seed",
            "617",
            "--controls",
            str(heads.source("short").parent),
        ]
    )
    exam.run(args)
    receipt = json.loads(capsys.readouterr().out)
    result, pin = heads.peft(directory)
    head = heads.select("short.league", 617)[0][0]
    assert receipt == dict(
        policy="short.league", seed=617, control=heads.WEIGHTS["short"], adapter=pin
    )
    assert set(f.name for f in directory.iterdir()) == {
        "adapter_model.safetensors",
        "adapter_config.json",
    }
    np.testing.assert_array_equal(result.a, head.a * np.float32(head.scale))
    np.testing.assert_array_equal(result.b, head.b)
    with pytest.raises(FileExistsError):
        exam.run(args)
    other = tmp_path / "other"
    with pytest.raises(ValueError, match="ensemble"):
        heads.expand(other, "short.league", None)
    with pytest.raises(ValueError, match="base"):
        heads.expand(other, "base", 617)
    with pytest.raises(ValueError, match="named"):
        heads.select("base", controls=tmp_path)
    (tmp_path / heads.source("short").name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        heads.expand(other, "short.league", 617, controls=tmp_path)
    assert not other.exists()


def test_agrees_with_original_torch_export(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    from atompile.fetch import digest
    from nanollm.posttrain import adapter

    name = "log.sft"
    seed = 1279
    pin = heads.expand(tmp_path / "portable", name, seed)["adapter"]
    head = heads.select(name, seed)[0][0]
    native = adapter.SparseLoRA(heads.ta.WIDTH, heads.RANK, 0, scale=head.scale, outputs=heads.ta.N)
    native.load_state_dict({"A": torch.tensor(head.a), "B": torch.tensor(head.b)}, strict=True)
    readout = adapter.Readout(
        torch.zeros((heads.ta.N, heads.ta.WIDTH)), torch.tensor(heads.tokens()), heads.VOCAB, 0
    )
    native.export(tmp_path / "native", "gpt-oss", readout)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        assert digest(tmp_path / "portable" / fn) == digest(tmp_path / "native" / fn)
    assert digest(tmp_path / "native" / "adapter_model.safetensors") == pin


def test_replay_actual_peft_at_full_width(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("peft")
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    check = importlib.import_module("check_turn_peft")
    states = heads.states_for(exam.questions())
    data = {k: v[:3] for k, v in states.items()}
    tag = "short.league"
    head = heads.select(tag, 617)[0][0]
    path = tmp_path / "adapter"
    pin = heads.expand(path, tag, 617)["adapter"]
    result = check.check(path, data, head)
    assert result["requests"] == 3 and result["frozen"] == 201013
    assert result["differences"] == 0 and result["weights"] == pin
    with pytest.raises(ValueError, match="tolerance"):
        check.check(path, data, heads.select("log.sft", 1279)[0][0])


def test_compact_release_rebuilds_the_peft_package(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    pack = importlib.import_module("turn_export")
    from atompile import integrity
    from atompile.fetch import digest

    # Use a short-horizon fit as a stand-in when testing the compact file layout.
    saved, _ = heads.select("short.league")
    groups = {"short": ("full.league",)}
    monkeypatch.setattr(heads, "GROUPS", groups)
    monkeypatch.setattr(heads, "WEIGHTS", {})
    with pytest.raises(ValueError, match="training comparisons"):
        pack.comparison_files()
    root = tmp_path / "source"
    root.mkdir()
    monkeypatch.setattr(heads, "source", lambda k: root / ("turn-" + k + "-heads.safetensors"))
    path = heads.source("short")
    raw = {
        "full.league.A": np.stack([h.a for h in saved]),
        "full.league.B": np.stack([h.b for h in saved]),
        "scale": np.array([saved[0].scale]),
    }
    save_file(raw, path)
    monkeypatch.setattr(heads, "WEIGHTS", {"short": digest(path)})
    monkeypatch.setattr(pack.controls, "process", lambda name, check: None)
    out = tmp_path / "package"
    heads.expand(out, "full.league", 617)
    controls = pack.save_controls(out)
    assert controls == {"controls/" + path.name: digest(path)}
    assert set(controls) <= integrity.head_files(pack.VERSION)
    report = dict(
        name="full.league.617",
        files={k: digest(out / k) for k in ("adapter_config.json", "adapter_model.safetensors")},
    )
    pack.compare_selected(out, report)
    with pytest.raises(ValueError, match="differ"):
        pack.compare_selected(out, dict(report, name="full.league.1279"))
    with pytest.raises(ValueError, match="candidate"):
        pack.compare_selected(out, dict(report, name="full.sft.617"))
    report["files"]["adapter_model.safetensors"] = "0" * 64
    with pytest.raises(ValueError, match="differ"):
        pack.compare_selected(out, report)


def test_full_turn_precision_and_native_answers():
    rows = exam.questions()
    states = heads.states_for(rows)
    record = json.loads(Path("reports/full-choices.json").read_bytes())
    saved = json.loads(Path("reports/heads-cycles.json").read_bytes())["models"]
    peft = json.loads(Path("reports/peft-cycles.json").read_bytes())["adapters"]
    assert set(saved) == set(peft) | set(heads.GROUPS["cycles"])
    for key, entry in saved.items():
        name, _, suffix = key.rpartition(".")
        if suffix.isdecimal():
            models, _ = heads.select(name, int(suffix))
            assert peft[key]["differences"] == 0
            assert peft[key]["choices"] == entry["choices"]
        else:
            models, _ = heads.select(key)
        assert all(h.training_precision for h in models)
        native, _ = heads.probabilities(states, models)
        double, _ = heads.probabilities(states, models, double=True)
        assert np.max(np.abs(native - double)) < 2e-5
        original = [r["choices"][key] for r in record["requests"]]
        assert original == [heads.ta.CODES[k] for k in native.round(10).argmax(-1)]
        changed = [
            (r["id"], original[i], heads.ta.CODES[k])
            for i, (r, k) in enumerate(zip(rows, double.round(10).argmax(-1), strict=True))
            if original[i] != heads.ta.CODES[k]
        ]
        assert changed == [(r["id"], r["selected"], r["double"]) for r in entry["double_changes"]]
    assert not saved[record["selected"]]["double_changes"]
