"""Check the bridge model file list and compact menu execution."""

from pathlib import Path

import numpy as np
import pytest

from atompile import bridge_release as layout
from atompile import integrity
from scripts.workshop import try_bridges as cli

p, c, api = layout.p, layout.c, layout.api


def test_layout(tmp_path):
    source = set(layout.files(Path("reports")))
    source.update(["architecture.json", "example.json"])
    for role, phase, seed in c.MODELS:
        name = f"{role}-{phase}-{seed}"
        path = layout.weights(tmp_path, name)
        assert path.relative_to(tmp_path).parts == (
            role,
            phase,
            str(seed),
            "adapter_model.safetensors",
        )
        source.add(str(path.relative_to(tmp_path)))
        source.add(str(path.with_name("adapter_config.json").relative_to(tmp_path)))
    for j in layout.GROUPS:
        source.add(str(layout.logits(tmp_path, "pairs", j).relative_to(tmp_path)))
    assert integrity.head_files(integrity.BRIDGE_PLAYERS) == source
    assert len(source) == 52
    assert layout.PREDICTIONS == 32224
    assert layout.PREDICTIONS * p.WIDTH == 193344
    assert all(len(pin) == 64 for pin in layout.implementation().values())
    for name in ("base", "designer", "../tester/fixed", "tester-league-0", "supervised-2731503"):
        with pytest.raises(ValueError):
            layout.weights(tmp_path, name)
    for part in (True, 5, -1):
        with pytest.raises(ValueError):
            layout.logits(tmp_path, "pairs", part)


def test_parse(tmp_path):
    q = tmp_path / "request.json"
    for s in ["[]", '{"programs":[],"level":16,"level":20}', '{"level":16}', "0" * 20000]:
        q.write_text(s)
        with pytest.raises(ValueError):
            cli.parse_request(q)
    q.write_text('{"level":20,"programs":[[2,3,4,5,6,7,8,9]]}')
    assert cli.parse_request(q)["level"] == 20
    for args in [
        ["--print-menu", "16", "--request", str(q)],
        ["--guard-service"],
        ["--live"],
        ["--seed", "828033", "--policy", "native"],
    ]:
        with pytest.raises(SystemExit):
            cli.main(args)


def test_batches(monkeypatch):
    from nanollm.workshop import bridge_duel as live

    words = [str(i) for i in range(p.CONTEXTS)]

    def pack(codec, texts, *, exhaustive):
        assert exhaustive and 0 < len(texts) <= c.PER and len(texts) % 16 == 0
        return texts

    monkeypatch.setattr(live.enc, "batch", pack)
    ids = np.arange(0, p.ACTIVE, 3, dtype=np.int64)
    parts = list(live.packets(None, words, ids))
    assert tuple(len(t) for _, t in parts) == c.SIZES
    for loc, items in parts:
        assert [words[j] for j in loc] == items
    small = list(live.packets(None, words, np.array([0, 13, 1685])))
    assert len(small) == 1
    assert small[0][1] == words[:16] + words[-16:]


def test_blocks():
    train = dict(plan={"revision": "rev", "tokenizer": "tok"})
    reports = [
        dict(part=i, case="pairs", prefix=dict(sha256=str(i)), scores="scores")
        for i in layout.GROUPS
    ]
    choices = {"runs": [reports]}
    result = layout.binding(train, choices)
    assert result["logits"] == 193344
    assert result["scores"] == {f"pairs-{i}": "scores" for i in layout.GROUPS}
    reports[-1]["case"] = "changed"
    with pytest.raises(ValueError):
        layout.binding(train, choices)


def test_published_model(release_snapshot):
    reports = Path("reports")
    if not (reports / "bridge-players-replay.json").is_file():
        pytest.skip("Awaiting the bridge player release")
    folder = release_snapshot(layout.NAME)
    stamp = layout.adapter(folder, reports)
    example = layout.read(folder / "example.json")
    assert layout.recorded(folder, sha256=stamp["sha256"]) == dict(model=stamp["sha256"], **example)


def test_subset_replay(tmp_path, monkeypatch):
    """Use mock neural scores to check batching, adapter order and the exact replay gate."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    import torch

    from atompile.fetch import digest
    from nanollm.workshop import bridge_duel as live
    from nanollm.workshop import bridge_package as pkg

    b = api.b
    if not b.INTERACTIONS.is_file():
        pytest.skip("Await interaction prompts")
    note = b.locked(digest(b.INTERACTIONS))
    menu = api.example(note)
    menu["programs"].reverse()
    rng = np.random.default_rng(109)
    blobs = {k: rng.normal(size=(p.CONTEXTS, p.WIDTH)).astype(np.float32) for k in c.order(False)}
    table = {}
    for j, n in enumerate(c.SIZES):
        ofs = j * c.PER
        table[str(j)] = c.pack({k: v[ofs : ofs + n] for k, v in blobs.items()}, n)
    plan = dict(revision="rev", tokenizer="tok")
    files = {k: (None, k, k) for k in blobs if k != "base"}
    monkeypatch.setattr(pkg, "verify", lambda *_: dict(sha256="pin"))
    monkeypatch.setattr(layout, "read", lambda _: dict(plan=plan))
    monkeypatch.setattr(layout, "paths", lambda *_: files)
    monkeypatch.setattr(layout, "note", lambda _: note)
    monkeypatch.setattr(layout, "measured", lambda _: table)
    monkeypatch.setattr(
        live.enc.common, "encoder", lambda _: (SimpleNamespace(revision="rev"), "tok")
    )
    monkeypatch.setattr(live.enc, "prompts", lambda _: list(map(str, range(p.ACTIVE))))
    monkeypatch.setattr(live.enc, "padded", lambda _: list(map(str, range(p.CONTEXTS))))
    monkeypatch.setattr(live.run.blocks, "Guard", lambda **_: nullcontext(lambda **kwargs: None))
    monkeypatch.setattr(live.run.blocks, "Weights", lambda _: None)
    monkeypatch.setattr(live.run.backbone, "checkpoint", lambda *_: None)
    monkeypatch.setattr(torch, "manual_seed", lambda *_: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)

    def encode(codec, words, *, exhaustive):
        assert exhaustive
        return SimpleNamespace(
            ids=torch.tensor(list(map(int, words))), lengths=torch.zeros(len(words), 2)
        )

    monkeypatch.setattr(live.enc, "batch", encode)
    monkeypatch.setattr(live.run.cache, "prefill", lambda net, ids, check, batch: ids)
    monkeypatch.setattr(live.enc.prefix, "validate", lambda *_: None)
    monkeypatch.setattr(live.players.shared, "zero", lambda player: setattr(player, "name", "base"))

    def restore(path, pin, player):
        assert path == pin
        player.name = path

    monkeypatch.setattr(live.run.prior, "restore", restore)

    class Mock:
        def __call__(self, ids, pos):
            assert pos.shape == (p.BATCH, 2)
            return torch.from_numpy(blobs[self.name][ids.numpy()])

    monkeypatch.setattr(live.run, "Player", lambda *_: Mock())
    for method, seed in [("native", None), ("league", None), ("fixed", p.SEEDS[-1])]:
        r = live.predict(menu, method, seed, tmp_path, tmp_path, sha256="pin")
        assert r.pop("model") == "pin"
        assert r.pop("players") == list(api.required(method, seed))
        _, _, ids = api.contexts(note, menu)
        assert r.pop("contexts") == len(api.batches(ids)) * p.BATCH
        assert r == api.recorded(note, menu, method, seed, blobs)
    blobs["base"][ids[0], 0] += 1
    with pytest.raises(ValueError, match="Fresh interaction"):
        live.predict(menu, "native", None, tmp_path, tmp_path)
