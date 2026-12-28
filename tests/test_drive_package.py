"""Verify shapes, PEFT arithmetic and release invariants without base model weights."""

import math
import re

import pytest
import torch
from safetensors.torch import save_file

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.workshop import adapter
from nanollm.workshop import drive_metrics as metrics
from nanollm.workshop import drive_package as bundle
from nanollm.workshop import drive_selection as data


def create(folder, bug=""):
    cfg = bundle.config()
    g = torch.Generator().manual_seed(307)
    factors = {k: torch.randn(*shape, generator=g) * 0.01 for k, shape in bundle.shapes().items()}
    key = next(iter(factors))
    if bug == "nan":
        factors[key][0, 0] = float("nan")
    if bug == "dimension":
        factors[key] = factors[key][:, :-1]
    if bug == "half":
        factors[key] = factors[key].half()
    if bug == "word":
        factors["base_model.model.lm_head.lora_A.weight"] = factors[key].clone()
    if bug == "rank":
        cfg["r"] = 32
    if bug == "wrong":
        cfg["revision"] = "unlocked"
    atomic_json(folder / "adapter_config.json", cfg)
    path = folder / "adapter_model.safetensors"
    save_file(factors, str(path))
    return "0" * 64 if bug == "digest" else digest(path)


def test_eight_factors_in_four_projections_only():
    cfg = bundle.config()
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32
    targets = {k for k, _, _ in adapter.input_output() if k != "lm_head"}
    assert len(targets) == 4
    for name in targets:
        assert re.fullmatch(cfg["target_modules"], name)
        assert not re.fullmatch(cfg["target_modules"], name.replace("35", "34"))
        assert not re.fullmatch(cfg["target_modules"], name.replace(".", "!"))
    assert not re.fullmatch(cfg["target_modules"], "lm_head")
    assert len(bundle.shapes()) == 8
    assert sum(map(math.prod, bundle.shapes().values())) == 331776 == bundle.PARAMETERS
    assert tuple(bundle.PATHS) == data.POLICIES[1:]
    files = integrity.head_files(integrity.DRIVE_SELECTOR)
    assert set(bundle.sources()).issubset(files)
    assert len(files) == 16
    assert len([k for k in files if k.endswith(".safetensors")]) == 3


@pytest.mark.parametrize("bug", ["nan", "dimension", "half", "word", "wrong", "rank", "digest"])
def test_inconsistent_factors(tmp_path, bug):
    with pytest.raises(ValueError):
        bundle.read(tmp_path, create(tmp_path, bug))


def test_peft_operator_matches_the_floating_point_training_update(tmp_path):
    pytest.importorskip("peft")
    raw = bundle.read(tmp_path, create(tmp_path))
    ops = bundle.operators(tmp_path, raw)
    assert len(ops) == 4 and all(r["rows"] == 6 and r["max_error"] < 1e-6 for r in ops.values())


def test_released_selector_and_archive_if_present():
    if not bundle.RECEIPT.exists():
        pytest.skip("Selector weights pending")
    receipt = metrics.read(bundle.RECEIPT)
    proof = metrics.read(bundle.AUDIT)
    assert proof["model"] == receipt["model"]
    assert receipt["sources"] == {k: digest(p) for k, p in bundle.sources().items()}
    assert proof["recovery"]["dataset"] == receipt["dataset"]
    assert proof["recovery"]["requests"] == 48 and proof["recovery"]["predictions"] == 192
    assert proof["recovery"]["panels"] == dict(test=192, refine=24, endurance=32)
    assert proof["recovery"]["replay"] == metrics.read(data.TRAIN)["checks"]
    assert len(proof["prompts"]) == len(metrics.read(data.SEAL)["options"])
    assert proof["shapes"] == {k: list(v) for k, v in bundle.shapes().items()}
    if bundle.STAGE.is_dir():
        assert bundle.verify(bundle.STAGE, receipt["model"]["sha256"]) == receipt["model"]
