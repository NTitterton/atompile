"""The restart check should work on CPU with only NumPy and Safetensors."""

import numpy as np
import pytest
from safetensors.numpy import save_file

from atompile.fetch import atomic_json, digest
from nanollm.checkpoints import factors, stages


def pair():
    raw, deploy = {}, {}
    for name in ["lm_head", *[f"model.layers.7.self_attn.{c}_proj" for c in "qkvo"]]:
        for suffix in ["A", "B"]:
            key = f"{name}.{suffix}"
            train = key.replace("lm_head", "action").replace("model.layers.7", "layers.0")
            v = np.full((2, 3), 0.1, dtype=np.float32)
            raw["weight/" + train] = v.copy()
            raw["opt/" + train + "/step"] = np.array(3, dtype=np.float32)
            for k in ("exp_avg", "exp_avg_sq"):
                raw[f"opt/{train}/{k}"] = v.copy()
            deploy[key] = v * 1.25 if key == "lm_head.A" else v
    return raw, deploy


def test_bitwise_readout_and_single_scaled_matrix():
    raw, deploy = pair()
    assert factors(raw, deploy, 3, 1.25) == dict(
        parameters=60, factors=10, optimizer_tensors=30, updates=3
    )
    with pytest.raises(ValueError, match="factor"):
        factors(raw, deploy, 3, 1.0)
    deploy["lm_head.B"][1, 1] = np.nextafter(np.float32(0.1), np.float32(0.2))
    with pytest.raises(ValueError, match="action.B"):
        factors(raw, deploy, 3, 1.25)


def test_readout_rejects_skipped_steps_and_broken_moments():
    raw, deploy = pair()
    with pytest.raises(ValueError, match="Adam"):
        factors(raw, deploy, 2, 1.25)
    stored = raw["opt/layers.0.self_attn.q_proj.A/exp_avg_sq"]
    for value in (np.nan, np.inf, -0.2):
        stored[0, 0] = value
        with pytest.raises(ValueError, match="Adam"):
            factors(raw, deploy, 3, 1.25)
    stored[0, 0] = 0.0
    raw["unknown"] = stored
    with pytest.raises(ValueError, match="Unexpected"):
        factors(raw, deploy, 3, 1.25)


def phase(folder, origin, initial=None):
    folder.mkdir()
    recipe = {
        "origin": origin,
        "phase": folder.name,
        "settings": {folder.name: {"epochs": 1}},
        "train": [{"rows": 4, "scale": 1.25}],
    }
    atomic_json(folder / "recipe.json", recipe)
    signature = digest(folder / "recipe.json")
    raw, deploy = pair()
    save_file(raw, folder / "state-0.safetensors")
    save_file(deploy, folder / "epoch-1.safetensors")
    # Choose epoch zero to distinguish the selected and the final deployment.
    deploy["lm_head.B"] += 1
    first = folder / "epoch-0.safetensors"
    if initial is None:
        save_file(deploy, first)
    else:
        first.write_bytes(initial.read_bytes())
    (folder / "best.safetensors").write_bytes(first.read_bytes())
    curve = [
        dict(epoch=0, sha256=digest(first)),
        dict(epoch=1, sha256=digest(folder / "epoch-1.safetensors"), training=dict(updates=3)),
    ]
    atomic_json(folder / "curve.json", curve)
    league = []
    if folder.name == "rl":
        (folder / "policy-0.safetensors").write_bytes(first.read_bytes())
        league = [digest(first)]
    atomic_json(
        folder / "latest.json",
        dict(
            recipe=signature,
            slot=0,
            sha256=digest(folder / "state-0.safetensors"),
            history=curve,
            updates=0,
            league=league,
        ),
    )
    atomic_json(
        folder / "result.json",
        dict(
            recipe=signature,
            model="gpt-oss",
            phase=folder.name,
            best=curve[0],
            parameters=60,
            history_sha256=digest(folder / "curve.json"),
            epochs=1,
            updates=3,
        ),
    )


def test_league_starts_with_supervised_selection(tmp_path):
    phase(tmp_path / "sft", "a" * 64)
    sft = tmp_path / "sft/best.safetensors"
    phase(tmp_path / "rl", digest(sft), sft)
    results = stages(tmp_path)
    assert results["sft"]["best_epoch"] == 0
    assert results["rl"]["opponents"] == 1
    assert results["rl"]["initial"] == results["sft"]["best"] != results["sft"]["final"]
    (tmp_path / "rl/policy-0.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="league history"):
        stages(tmp_path)


@pytest.mark.parametrize("recipe", ["best", "epoch-1"])
def test_reject_league_initialized_from_final_instead_of_selected(tmp_path, recipe):
    phase(tmp_path / "sft", "a" * 64)
    recorded = tmp_path / f"sft/{recipe}.safetensors"
    phase(tmp_path / "rl", digest(recorded), tmp_path / "sft/epoch-1.safetensors")
    with pytest.raises(ValueError, match="selected supervised"):
        stages(tmp_path)
