"""Prove that competing adapters, diagnoses and measurements cannot be interchanged."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from test_repair_release import TOKENS

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.workshop import adapter, credit, filtered, transformers_policy
from nanollm.workshop import credit_publication as bundle


def sample(tmp_path):
    gen = torch.Generator().manual_seed(599)
    paths = {}
    for k in bundle.PATHS:
        path = tmp_path / (k + ".safetensors")
        factors = {
            k: torch.randn(shape, generator=gen) * 0.01 for k, shape in adapter.shapes().items()
        }
        save_file(factors, path)
        paths[k] = path
    dest = tmp_path / "policies"
    info = bundle.export(dest, paths, TOKENS)
    return dest, info, {name: digest(p) for name, p in paths.items()}


def test_different_factors_for_the_same_number_language(tmp_path):
    folder, info, weights = sample(tmp_path)
    names = integrity.head_files(integrity.CREDIT)
    stored = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    assert stored <= names and len(stored) == 10 and len(names) == 19
    actual, variants = bundle.restore(folder, weights)
    assert actual == info and tuple(variants) == tuple(bundle.PATHS)
    assert info["grammar"] == adapter.architecture(TOKENS)["grammar"]
    assert len(set(weights.values())) == 3
    with pytest.raises(ValueError, match="Wrong mechanical"):
        bundle.restore(folder, dict(weights, gain=weights["preference"]))
    atomic_json(folder / "architecture.json", dict(info, paths=dict(bundle.PATHS, random=".")))
    with pytest.raises(ValueError, match="variants"):
        bundle.restore(folder, weights)


def test_all_credit_policies_in_120b_layout(monkeypatch, tmp_path):
    pytest.importorskip("peft")
    from pathlib import Path

    from transformers import GptOssConfig

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import hf_probe

    root, info, weights = sample(tmp_path)
    tok = SimpleNamespace(encode=lambda *a, **kw: TOKENS)

    def load(folder, sha):
        assert sha == "b" * 64 and folder == root
        return dict(sha256=sha), info, {}

    monkeypatch.setattr(bundle, "check_bundle", load)
    for name, sub in bundle.PATHS.items():
        model = hf_probe.skeleton(GptOssConfig())
        client = transformers_policy.RepairPolicy(model, tok, root, sha256="b" * 64, policy=name)
        assert len(hf_probe.compare(client.model, root / sub)) == 10
        del client, model


def test_preference_starts_from_gain(tmp_path):
    dst = tmp_path / "training"
    dst.mkdir()
    reference = {"sft": "x"}
    origin = dict(training={}, weights={}, reference=reference)
    for k in credit.NAMES:
        path = dst / (k + ".json")
        if k == "preference":
            epochs = [dict(epoch=0, updates=[], sha256="gain")]
            epochs.extend(
                dict(epoch=i, updates=[dict(round=1, pairs=8)], sha256=k) for i in (1, 2, 3)
            )
            cfg = dict(protocol=credit.PIN, anchor="gain", original=reference)
            updates = 3
        else:
            epochs = [
                dict(
                    epoch=i,
                    validation=dict(examples=1152),
                    train=dict(examples=2304, participating=1147),
                    sha256=k if i else "start",
                )
                for i in range(6)
            ]
            cfg = filtered.recipe(k)
            updates = 360
        doc = dict(epochs=epochs, updates=updates, adapter=k, protocol=cfg)
        atomic_json(path, doc)
        origin["training"][k] = digest(path)
        origin["weights"][k] = k
    bundle.verify_training(tmp_path, origin)
    doc["protocol"]["anchor"] = "random"
    atomic_json(path, doc)
    origin["training"]["preference"] = digest(path)
    with pytest.raises(ValueError, match="reference"):
        bundle.verify_training(tmp_path, origin)
