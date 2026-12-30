"""Confirm that the intended archive contains all and only the advertised files."""

import importlib
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")
m = importlib.import_module("nanollm.workshop.pair_package")


def test_exact_package():
    study = m.integrity.PAIR_DESIGNERS
    items = set(m.sources()) | {"architecture.json", "example.json"}
    items.update(str(v) for _, v in m.earlier.extras(Path("a"), [Path("b"), Path("c")]))
    for _, _, path in m.sh.options():
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            items.add(str(Path(path) / name))
    assert items == set(m.integrity.head_files(study))
    assert len(items) == 52
    assert len([v for v in items if v.endswith("adapter_model.safetensors")]) == 12
    assert set(m.study()) == {"package", "reader", "common", "shared", "scripts"}
    assert m.sources()["evaluation.json"].name == "combination-equilibria.json"


def test_vocabulary():
    h = m.fit.read(m.f.query.TOKENS)
    config = m.architecture(
        dict(run=dict(prefix_plan=h["train"], prefix=dict(plan=h["train"]))), "a" * 64
    )
    assert config["tokens"] == h["test"]["actions"]
    assert config["words"] == [*map(str, range(10, 37)), *map(str, range(8))]
    assert len(config["query_offsets"]) == 17 and config["final_batch"] == 16


def test_released_pair_players():
    if not m.EXPORT.is_file():
        pytest.skip("Waiting for portable factors")
    note = m.fit.read(m.EXPORT)
    audit = m.fit.read(m.AUDIT)
    assert note["model"] == audit["model"]
    for key, value in m.study().items():
        assert note[key] == audit[key] == value
    assert set(note["adapters"].values()) == set(
        m.sh.adapter_hashes(m.fit.read(m.f.REPORT)).values()
    )
    assert audit["recovery"]["predictions"] == 6240
    assert len(audit["operators"]["operators"]) == 12
