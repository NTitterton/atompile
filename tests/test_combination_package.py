"""Verify the two complete adapter layouts and both copies of the raw readouts."""

from pathlib import Path

import numpy as np
import pytest
import torch

from nanollm.posttrain.encode import save
from nanollm.workshop import combination_package as p


@pytest.mark.parametrize("order", p.q.ORDERS)
def test_architecture(order):
    plan = p.fit.read(p.f.query.TOKENS)[order]
    training = dict(order=order, run=dict(prefix_plan=plan, prefix=dict(plan=plan)))
    cfg = p.architecture(training, "manifest")
    assert cfg["query_offsets"] == plan["tokens"]["offsets"]
    assert cfg["training_columns"] == "physical"
    assert cfg["deployment_columns"] == order
    assert cfg["paths"]["2731503-league"] == "."
    assert len(cfg["markers"]) == 17
    assert cfg["tester"] == p.w.architecture(training, "manifest")["tester"]
    with pytest.raises(ValueError, match="layouts"):
        p.architecture(dict(training, order="other"), "m")


def test_layout():
    paths = set(p.sources())
    model, first, second = Path("models"), Path("a"), Path("b")
    for order in p.q.ORDERS:
        root = p.directory(Path("."), order)
        for name in ("example.json", "architecture.json"):
            paths.add(str(root / name))
        extras = dict(p.extras(model, (first, second)))
        assert len(extras) == 9
        assert extras[first / "scores.safetensors"] == Path("logits/scores.safetensors")
        assert extras[second / "scores.safetensors"] == Path("logits/alternate.safetensors")
        paths.update(str(root / name) for name in extras.values())
        for seed, role, sub in p.sh.options():
            file = p.weights(Path("."), order, seed, role)
            assert file.parent == root / sub
            paths.update((str(file), str(file.parent / "adapter_config.json")))
    assert len([name for name in paths if name.endswith("adapter_model.safetensors")]) == 24
    assert paths == p.integrity.head_files(p.integrity.COMBINATION_PLAYERS)
    with pytest.raises(ValueError, match="separate"):
        list(p.extras(model, (first, first)))
    with pytest.raises(ValueError, match="layout"):
        p.directory(model, "unseen")


def test_training_view():
    costs = p.api.c
    table = costs.Panel("train", ((),) * 256, np.full((256, 38), 146, dtype="<i4"))
    data = p.archive.phase_table(17, table, "train")

    class Store:
        @staticmethod
        def batches(config, split, *, offset, take):
            assert offset == 17 * 256 and take == 256
            return data.to_batches(max_chunksize=121)

    db = p.TrainingView(Store())
    assert p.api.w.panel(db, "train", 17).pack() == table.pack()
    with pytest.raises(ValueError, match="training phase"):
        list(db.batches("panels", "test", offset=17 * 256, take=256))
    data = data.set_column(1, "phase", [[1] * 256])
    with pytest.raises(ValueError, match="training phase"):
        p.api.w.panel(db, "train", 17)


def test_duplicate():
    old = p.fit.read(p.w.r.FIT)
    with pytest.raises(ValueError, match="24"):
        p.adapters(dict.fromkeys(p.q.ORDERS, old))


@pytest.mark.parametrize("order", p.q.ORDERS)
def test_roundtrip(order, tmp_path):
    paths = [tmp_path / s for s in ("models", "one", "two")]
    models, first, second = paths
    plans = dict(protocol="demo", order=order)
    training = dict(order=order, run=dict(**plans, seeds={str(s): dict(seed=s) for s in p.g.SEEDS}))
    prefix = dict(plan={}, sha256="xyz", torch="test", cuda="test")
    choices = dict(order=order, runs=[dict(prefix=prefix, seconds=i) for i in (1, 2)])
    p.atomic_json(models / "fit.json", training["run"])
    for dest, doc in zip((first, second), choices["runs"], strict=True):
        p.atomic_json(dest / "run.json", doc)
    for src, _ in p.extras(models, (first, second)):
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text(str(src))
    for seed, role, _ in p.sh.options():
        (models / str(seed) / (role + ".safetensors")).write_text(role)
    root = tmp_path / "export"
    p.store(models, (first, second), root, training, choices)
    restored, runs = p.unpack(root, tmp_path / "unpack", training, choices, plans)
    assert all(
        p.fit.read(path / "run.json") == v for path, v in zip(runs, choices["runs"], strict=True)
    )
    assert p.fit.read(restored / "plan.json") == plans
    assert p.fit.read(restored / "fit.json") == training["run"]
    for path, other in zip(
        p.extras(models, (first, second)), p.extras(restored, runs), strict=True
    ):
        assert path[0].read_bytes() == other[0].read_bytes() and path[1] == other[1]
    for seed, role, _ in p.sh.options():
        assert (restored / str(seed) / (role + ".safetensors")).read_text() == role
    with pytest.raises(ValueError, match="prediction"):
        p.store(models, (second, first), tmp_path / "wrong", training, choices)


@pytest.mark.parametrize("order", p.q.ORDERS)
def test_repeat(order, tmp_path, monkeypatch):
    monkeypatch.setattr(p.role_io, "check_scores", lambda *args: None)
    training = dict(order=order)
    probes = [
        p.q.Feedback(
            "0" * 16, 2, np.broadcast_to(np.array([7, 6, 4, 8])[None, :, None], (16, 4, 8)).copy()
        )
    ] * 2
    z = {k: torch.zeros(2, p.api.p.width(k)) for k in p.api.p.PLAYERS}
    z["base"][:, 0] = 4
    raw = {k: v.tolist() for k, v in z.items()}
    prefix = dict(plan={}, sha256="xyz", torch="test", cuda="test")
    picks = p.api.act.decode(raw, probes, order)[0]
    choices = dict(
        order=order, runs=[dict(prefix=prefix)] * 2, payload=p.b.a.stamp(raw), picks=picks
    )
    root = tmp_path / "logits"
    root.mkdir()
    for name in p.MODES:
        save(z, root / (name + ".safetensors"))
    assert p.payload(tmp_path, training, choices, probes) == raw
    assert picks["designs"]["base"][0][0] == ("0" if order == "physical" else "2")
    assert picks["designs"]["base"][0][1:] == "0" * 15
    for modified in (
        dict(choices, runs=choices["runs"][:1]),
        dict(choices, picks={}),
        dict(choices, order="other"),
    ):
        with pytest.raises(ValueError):
            p.payload(tmp_path, training, modified, probes)
    z["base"][0, 5] = 1.25
    save(z, root / "alternate.safetensors")
    with pytest.raises(ValueError, match="reproduce"):
        p.payload(tmp_path, training, choices, probes)


def test_full_release():
    if not p.EXPORT.exists():
        pytest.skip("Wait for the published combination adapters")
    info = p.fit.read(p.EXPORT)
    dataset, results = p.study()
    assert info["dataset"] == dataset["sha256"]
    assert p.adapters({k: p.fit.read(v) for k, v in p.f.OUTPUT.items()}) == info["adapters"]
    assert results["submitted"] == dataset["choices"]
    if p.STAGE.exists():
        assert p.verify(p.STAGE, info["model"]["sha256"]) == info["model"]
