"""Confirm that the intended archive contains all and only the advertised files."""

import importlib
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")
m = importlib.import_module("nanollm.workshop.feedback_package")


def test_exact_package():
    study = m.integrity.FEEDBACK_DESIGNERS
    items = set(m.sources()) | {"architecture.json", "example.json"}
    items.update(str(v) for _, v in m.earlier.extras(Path("a"), [Path("b"), Path("c")]))
    for _, _, path in m.sh.options():
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            items.add(str(Path(path) / name))
    assert items == set(m.integrity.head_files(study))
    assert len(items) == 56
    assert len([v for v in items if v.endswith("adapter_model.safetensors")]) == 12
    assert set(m.study()) == {"package", "reader", "common", "shared", "scripts", "controls"}
    assert m.sources()["evaluation.json"].name == "load-feedback-tokens.json"


def test_vocabulary_and_reference():
    training = m.fit.read(m.driver.REPORT)
    cfg = m.architecture(training, "a" * 64)
    assert cfg["controls"] == m.CONTROLS == m.fit.read(m.old.EXPORT)["model"]["sha256"]
    assert cfg["views"] == dict(plain="scores", informed="alternate")
    assert (
        cfg["width"] == 400
        and cfg["query_offsets"] == training["run"]["prefix_plan"]["tokens"]["offsets"]
    )
    assert cfg["trained"] == "informed"
    assert cfg["words"] == list(m.m.g.WORDS)
    assert m.old.architecture(m.fit.read(m.old.f.REPORT), "a" * 64)["width"] == 384
    training["run"]["prefix_plan"]["actions"][0] += 1
    with pytest.raises(ValueError, match="vocabulary"):
        m.architecture(training, "a" * 64)
    assert m.sources()["pair.json"] == m.old.sources()["settings.json"]


def test_repeat_required_for_each_prompt():
    raw = {k: [dict(scores=k, prompt=k), dict(scores=k, prompt=k)] for k in m.m.VIEWS}
    assert m.first({"runs": raw})["runs"] == [raw[k][0] for k in m.m.VIEWS]
    raw["plain"][1]["scores"] = "different"
    with pytest.raises(ValueError, match="Unmatched"):
        m.first({"runs": raw})


def test_all_feedback_players():
    if not m.AUDIT.exists():
        pytest.skip("Awaiting the completed release")
    proof = m.fit.read(m.AUDIT)
    note = m.fit.read(m.EXPORT)
    assert all(note[k] == proof[k] == v for k, v in m.study().items())
    assert note["adapters"] == m.sh.adapter_hashes(m.fit.read(m.driver.REPORT))
    assert proof["recovery"]["predictions"] == 48000
    assert proof["recovery"]["logits"] == 15866880
    assert len(proof["operators"]["operators"]) == 12
