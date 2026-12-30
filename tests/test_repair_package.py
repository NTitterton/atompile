"""Verify the two complete adapter layouts and both copies of the raw readouts."""

from pathlib import Path

import pytest

from nanollm.workshop import repair_package as p


@pytest.mark.parametrize("order", p.task.MODES)
def test_architecture(order):
    plan = p.fit.read(p.f.query.TOKENS)["ranked"]
    training = dict(order="ranked", mode=order, run=dict(prefix_plan=plan, prefix=dict(plan=plan)))
    cfg = p.architecture(training, "manifest")
    assert cfg["query_offsets"] == plan["tokens"]["offsets"]
    assert cfg["order"] == "ranked"
    assert cfg["mode"] == order
    assert cfg["paths"]["2731503-league"] == "."
    assert len(cfg["markers"]) == 17
    assert cfg["tester"] == p.w.architecture(training, "manifest")["tester"]
    with pytest.raises(ValueError, match="codes"):
        p.architecture(dict(training, order="other"), "m")


def test_layout():
    paths = set(p.sources())
    model, first, second = Path("models"), Path("a"), Path("b")
    for order in p.task.MODES:
        root = p.directory(Path("."), order)
        for name in ("example.json", "architecture.json"):
            paths.add(str(root / name))
        extras = dict(p.earlier.extras(model, (first, second)))
        assert len(extras) == 9
        assert extras[first / "scores.safetensors"] == Path("logits/scores.safetensors")
        assert extras[second / "scores.safetensors"] == Path("logits/alternate.safetensors")
        paths.update(str(root / name) for name in extras.values())
        for seed, role, sub in p.sh.options():
            file = p.weights(Path("."), order, seed, role)
            assert file.parent == root / sub
            paths.update((str(file), str(file.parent / "adapter_config.json")))
    assert len([name for name in paths if name.endswith("adapter_model.safetensors")]) == 24
    assert paths == p.integrity.head_files(p.integrity.TOOTH_REPAIRERS)
    with pytest.raises(ValueError, match="separate"):
        list(p.earlier.extras(model, (first, first)))
    with pytest.raises(ValueError, match="layout"):
        p.directory(model, "unseen")


def test_duplicate():
    old = p.fit.read(p.w.r.FIT)
    with pytest.raises(ValueError, match="24"):
        p.adapters(dict.fromkeys(p.task.MODES, old))


def test_checked_study():
    if not p.archive.RECEIPT.exists():
        pytest.skip("Awaiting game snapshot")
    snapshot, results = p.study()
    assert snapshot["choices"] == results["choices"]
    assert snapshot["training"] == p.digest(p.f.labels.TRAIN)
