"""Verify the weights contract independently of CUDA and training."""

from pathlib import Path

import pytest

from atompile import reply_release as r

reports = Path("reports")


def test_inventory():
    sizes = sum(sum(r.actions.columns(k).values()) for k in r.actions.MODES)
    assert sizes * r.actions.N == 8309760
    assert len(r.actions.DESIGNERS) * r.actions.N == 11520
    items = set(r.files(reports)) | {"architecture.json", "example.json"}
    items.update(p for *_, p in r.extras())
    items.update("logits/" + mode + ".safetensors" for mode in r.actions.MODES)
    for _, _, _, _, path in r.variants():
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            items.add(str(Path(path) / name))
    assert len(items) == 60
    assert items == r.integrity.head_files(r.integrity.REPLY_DESIGNERS)
    assert len(r.scripts(r.IMPLEMENTATION)) == len(r.IMPLEMENTATION.split())


def test_matching_start():
    paths = r.files(reports)
    cfg = r.read(paths["settings.json"])
    assert cfg["inputs"] == r.digest(paths["inputs.json"])
    assert cfg["training_audit"] == r.digest(paths["controls.json"])
    assert cfg["plan"] == r.digest(paths["placements.json"])
    assert cfg["tokens"]["informed"] == r.digest(paths["markers.json"])
    for mode in r.actions.MODES:
        assert cfg["earlier"][mode] == r.digest(paths[mode + "-training.json"])
    assert r.read(paths["controls.json"])["version"]


def test_distinctness():
    def groups(same):
        def entry(mode, seed):
            files = {
                role + ".safetensors": r.actions.key("plain" if same else mode, seed, role)
                for role in r.actions.ROLES
            }
            return dict(files=files)

        return dict(
            modes={
                m: dict(run=dict(seeds={str(k): entry(m, k) for k in r.actions.SEEDS}))
                for m in r.actions.MODES
            }
        )

    assert set(r.hashes(groups(False))) == set(r.actions.DESIGNERS)
    with pytest.raises(ValueError):
        r.hashes(groups(True))


def test_release(release_pair):
    data, weights = release_pair(r.SOURCE, r.NAME)
    manifest = r.read(reports / "load-feedback-dataset.json")["sha256"]
    r.integrity.verify(data, sha256=manifest)
    assert r.adapter(weights, reports)["experiment"] == r.integrity.REPLY_DESIGNERS
