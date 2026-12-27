"""End-to-end recovery from synthetic, disjoint two-edit comparisons."""

import copy
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pytest
from test_repair_comparison import generations
from test_repair_dataset import measured_files

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import save
from nanollm.rival import game, repair
from nanollm.workshop import assess, dataset, episodes, generate, reset_test, study, supervised
from nanollm.workshop import episode_archive as files


def test_mark_shared_examples_before_combining():
    first = pa.table({"id": ["league.000.01"]})
    a = files.annotate(first, 0).to_pylist()[0]
    assert a["id"] == "reset.000.01" and a["shared_id"] == "league.000.01"
    b = files.annotate(pa.table({"id": ["league.023.01"]}), 23).to_pylist()[0]
    assert b["shared_id"] is None and b["episode"] == 11 and b["within_episode"] == 1
    with pytest.raises(ValueError, match="round"):
        files.annotate(first, 1)
    assert files.counts()["receipts"] == dict(train=99, test=456)
    assert files.counts()["trials"] == dict(test=3072)


def test_different_game_recovered_on_second_half(tmp_path, monkeypatch):
    old, ctrl, old_sha, ctrl_sha = measured_files(tmp_path, monkeypatch, control_cycles=2)
    first = tmp_path / "repairs"
    base = dataset.prepare(first, old, ctrl, old_sha, ctrl_sha)
    source = base["models"]
    ref = dataset.read(old / "league" / "league.json")
    spec = copy.deepcopy(episodes.settings())
    spec["evaluation"].update(first=6, stop=12)
    spec["inputs"].update(
        {
            "repair-league": source["updates"],
            "repair-supervised": source["supervised"],
            "repairs-selection": ctrl_sha,
        }
    )
    monkeypatch.setattr(episodes, "original", lambda: ref)
    monkeypatch.setattr(episodes, "settings", lambda: spec)
    monkeypatch.setattr(supervised, "chosen", lambda folder: folder / "anchor.safetensors")
    root = tmp_path / "new"
    arena, tests = root / "league", root / "evaluation"
    arena.mkdir(parents=True)
    monkeypatch.setattr(episodes, "ROOT", root)
    monkeypatch.setattr(study, "ROOT", old)
    monkeypatch.setattr(repair, "ROOT", ctrl)
    monkeypatch.setattr(reset_test, "SEAL", tmp_path / "locked.json")
    monkeypatch.setattr(reset_test, "REPORT", tmp_path / "results.json")
    monkeypatch.setattr(files, "COUNTS", tmp_path / "changes.json")
    with ThreadPoolExecutor(2) as pool:
        # Real checkpoint handling and simulator receipts, simulated policy and unseated trials.
        episodes.run(old, arena, prepare=True, limit=2, reserve=1)
        result = episodes.run(
            old, arena, pool=pool, net=True, codec=True, check=lambda: None, reserve=1
        )
        assert result["rounds"][:2] == ref["rounds"][:2]
        assert result["rounds"][2]["seal"] != ref["rounds"][2]["seal"]
        assert episodes.run(old, arena) == result
        origin, _ = reset_test.prepare(old, arena, load=False)
        assess.repairs(tests, list(reset_test.sessions()), origin, pool, generations)
        book, _ = reset_test.selection(tests, origin)
        save(reset_test.SEAL, book)
        seal = digest(reset_test.SEAL)
        reset_test.run_panel(tests, reset_test.SEAL, seal, pool, 1)
    compare = reset_test.measure(tests, origin, reset_test.SEAL, seal, ctrl, dataset.SEAL, ctrl_sha)
    save(reset_test.REPORT, compare)
    _, report = files.training(arena)
    save(files.COUNTS, report)
    out = tmp_path / files.NAME
    record = files.prepare(out, first, base["dataset"]["sha256"], seal)
    sha = record["dataset"]["sha256"]
    reader = Snapshot(out, sha256=sha)
    decisions = files.read(reader, "decisions", "train")
    assert decisions["shared_id"].null_count == 264 and len(decisions) == 288
    assert set(files.read(reader, "deployed", "test")["index"].to_pylist()) == set(range(6, 12))

    def no_calls(*args, **kw):
        pytest.fail("Audit cannot need generation, optimization or new measurements")

    monkeypatch.setattr(game, "launch", no_calls)
    monkeypatch.setattr(generate, "generate", no_calls)
    monkeypatch.setattr(episodes, "run", no_calls)
    proof = files.audit(out, sha, first, tmp_path / "replay")
    assert proof["counts"] == {k: sum(v.values()) for k, v in reader.counts.items()}
    assert proof["selection"] == seal
