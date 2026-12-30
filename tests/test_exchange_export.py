"""Recover all twelve exchange policies without authorizing an unlisted file."""

from pathlib import Path

import pytest
import torch

from nanollm.posttrain.encode import save
from nanollm.workshop import exchange_package as pkg

d = pkg.db


def test_architecture():
    plan = dict(
        tokens=dict(vocabulary={ch: i for i, ch in enumerate(pkg.enc.prefix.WORDS)}),
        revision="locked",
    )
    training = dict(run=dict(prefix_plan=plan, prefix=dict(plan=plan)))
    cfg = pkg.architecture(training, "7" * 64)
    assert cfg["template"].count("{prompt}") == 1 and cfg["revision"] == "locked"
    assert cfg["tokens"] == list(range(14)) and cfg["width"] == 1280
    assert cfg["instruction"] == d.prompts.INSTRUCTION
    assert cfg["queries"] == 192 and cfg["tester_marker"] == d.prompts.TESTER
    assert cfg["prefix_batch"] == cfg["final_batch"] == 1
    assert len(cfg["paths"]) == 12 and cfg["paths"]["2731503-league"] == "."


def test_layout():
    models = Path("models")
    submissions = Path("choices")
    files = {*pkg.sources(), "architecture.json", "example.json"}
    other = dict(pkg.extras(models, submissions))
    for mode in pkg.MODES:
        assert other[submissions / (mode + ".safetensors")] == Path("logits") / (
            mode + ".safetensors"
        )
    assert len(other) == 9
    files.update(map(str, other.values()))
    for seed, role, path in pkg.sh.options():
        name = pkg.weights(Path("."), seed, role)
        assert name.parent == Path(path)
        files.update((str(name), str(name.parent / "adapter_config.json")))
    assert files == pkg.integrity.head_files(pkg.integrity.EXCHANGE_PLAYERS)


def test_payload(monkeypatch, tmp_path):
    monkeypatch.setattr(pkg.role_io, "check_scores", lambda *a: None)
    key = "a" * 64
    first = [-1, [0, 1], 90, 110, 15, 501]
    second = [1, [4, 5], 60, 110, 16, 390]
    parts = sorted([first, second], key=lambda ch: d.api.order(key, *ch[:2]))
    row = dict(
        id="one",
        parent=key,
        chains=parts,
        pairs=[[parts.index(first), parts.index(second)]],
        screen="+",
    )
    folder = tmp_path / "logits"
    folder.mkdir()
    raw = {}
    for mode in pkg.MODES:
        z = {k: torch.zeros(1, d.c.width(k, d.api.MAX_CHAINS)) for k in d.c.PLAYERS}
        save(z, folder / (mode + ".safetensors"))
        raw[mode] = d.c.compact({k: v.numpy() for k, v in z.items()}, [row])
    note, _ = d.c.commit(raw, [row], {k: [0] for k in d.t.CONTROLS})
    record = dict(
        **note,
        payload=d.api.fingerprint(raw),
        ids=["one"],
        version="exchange-choices-1",
        protocol=d.api.SPEC,
        runs={
            stage: {
                m: dict(sha256="a", prefix=dict(sha256="b", plan={}, torch="v", cuda="v"))
                for m in pkg.MODES
            }
            for stage in pkg.p.STAGES
        },
    )
    cases = [(None, row)]
    assert pkg.payload(tmp_path, {}, record, cases) == raw
    assert pkg.example(cases, record, raw)["decision"]["tester"]["index"] == 0
    with pytest.raises(ValueError):
        pkg.payload(tmp_path, {}, dict(record, payload="bad"), cases)
    record["runs"]["repeat"]["original"]["prefix"]["sha256"] = "changed"
    with pytest.raises(ValueError):
        pkg.payload(tmp_path, {}, record, cases)


def test_copy(tmp_path):
    data = tmp_path / "data"
    data.write_bytes(b"yes")
    redirect = tmp_path / "link"
    redirect.symlink_to(data)
    target = tmp_path / "target"
    for source, dest in [(redirect, target), (target, data), (data, data), (data, redirect)]:
        with pytest.raises(ValueError):
            pkg.copy_one(source, dest)
    pkg.copy_one(data, target)
    assert target.read_bytes() == b"yes"


def test_real_artifacts(release_snapshot):
    if not pkg.EXPORT.is_file():
        pytest.skip("Pending complete export")
    file = pkg.fit.read(pkg.EXPORT)
    assert set(file["adapters"]) == set(pkg.sh.layout())
    assert len(set(file["adapters"].values())) == 12
    snapshot = release_snapshot(pkg.NAME)
    assert pkg.verify(snapshot, file["model"]["sha256"]) == file["model"]
