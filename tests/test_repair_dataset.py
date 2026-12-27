"""Exercise every table and both selection replays without a GPU or inference service."""

from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pytest
import torch
from safetensors.torch import save_file
from test_repair_comparison import generations
from test_repair_release import abort, model

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.rival import game, league, repair, repair_results
from nanollm.workshop import (
    assess,
    compare,
    contest,
    dataset,
    evidence,
    experience,
    generate,
    head,
    study,
)


def tape(*args, draws, seed, step, **kwargs):
    n = contest.cfg()["lanes"] * draws
    legal = head.field_mask("cpu").float()
    p = (legal / legal.sum(1, keepdim=True)).repeat(n, 1, 1)
    chosen = torch.stack(
        [generate.draw(p[:, i], seed=seed, step=step, field=i) for i in range(6)], dim=1
    )
    return generate.Tape(torch.zeros(n, 10, 4), torch.full((n,), 5), chosen, p)


def synthetic_fit(root, pool, monkeypatch):
    # Only synthetic input to the publication tests. The public build additionally
    # requires every epoch, Adam checkpoint chain and final selected model.
    out = root / "supervised"
    out.mkdir(parents=True)
    anchor = out / "anchor.safetensors"
    save_file({"tiny": torch.ones(1)}, anchor)
    atomic_json(out / "recipe.json", dict(source="test"))
    epochs = [
        dict(
            epoch=i,
            validation=dict(examples=1152, nll=i + 1),
            train=dict(examples=2304),
            sha256=digest(anchor),
        )
        for i in range(6)
    ]
    report = dict(
        epochs=epochs,
        protocol=study.PIN,
        selected=epochs[1],
        updates=360,
        parameters=851776,
        recipe=digest(out / "recipe.json"),
        rehearsal=False,
    )
    atomic_json(out / "supervised.json", report)
    monkeypatch.setattr(generate, "generate", tape)

    def update(*a):
        return {"test": True}, {"tiny": torch.zeros(1)}, {"adam": torch.ones(1)}

    monkeypatch.setattr(contest, "replay_policy", update)
    arena = root / "league"
    arena.mkdir()
    note = contest.train(
        arena, anchor, pool=pool, net=True, codec=True, check=lambda: None, reserve=1
    )
    return dict(
        base=study.settings()["revision"],
        sft=digest(anchor),
        supervised=digest(out / "supervised.json"),
        updates=digest(arena / "league.json"),
        league=note["adapter"],
    )


def measured_files(tmp_path, monkeypatch, *, control_cycles=1):
    config = copy.deepcopy(study.settings())
    config["evaluation"].update(sessions=6, resamples=16)
    monkeypatch.setattr(study, "settings", lambda: config)
    controls = copy.deepcopy(repair.plan())
    controls["sessions"]["per_opening"] = control_cycles
    controls["analysis"]["resamples"] = 16
    monkeypatch.setattr(repair, "plan", lambda: controls)
    monkeypatch.setattr(game, "launch", abort)
    monkeypatch.setattr(assess, "SEAL", tmp_path / "picks.json")
    monkeypatch.setattr(compare, "REPORT", tmp_path / "scores.json")
    monkeypatch.setattr(dataset, "SEAL", tmp_path / "controls.json")
    monkeypatch.setattr(dataset, "REPORT", tmp_path / "other-scores.json")
    root = tmp_path / "run"
    tests = root / "evaluation"
    other = tmp_path / "other"
    indices = list(range(6))
    with ThreadPoolExecutor(max_workers=2) as pool:
        source = synthetic_fit(root, pool, monkeypatch)
        monkeypatch.setattr(assess, "preparation", lambda root, load: (source, None))
        assess.repairs(tests, indices, source, pool, generations)
        for index in range(repair.size()):
            repair.session(other, index, pool, model)
        book, _ = assess.select(tests, source)
        league.ensure(assess.SEAL, book, verify=False)
        sha = digest(assess.SEAL)
        baseline = repair_results.seal(other, dataset.SEAL, verify=False)
        assess.run_panel(tests, assess.SEAL, sha, indices, pool, 1)
    repair_results.test(
        other, dataset.SEAL, baseline, range(repair.size()), 1, verify=False, reserve=1
    )
    repair_results.measure(other, dataset.SEAL, baseline, dataset.REPORT, verify=False)
    compare.measure(
        tests, source, assess.SEAL, sha, other, dataset.SEAL, baseline, compare.REPORT, verify=False
    )
    return root, other, sha, baseline


def test_all_physical_tables_and_raw_recovery(tmp_path, monkeypatch):
    root, other, sha, control = measured_files(tmp_path, monkeypatch)

    def no_calls(*args, **kwargs):
        pytest.fail("No generation or integration may run during recovery")

    monkeypatch.setattr(generate, "generate", no_calls)
    monkeypatch.setattr(game, "launch", no_calls)
    dest = tmp_path / "dataset"
    summary = dataset.prepare(dest, root, other, sha, control)
    pin = summary["dataset"]["sha256"]
    db = Snapshot(dest, sha256=pin)
    assert db.counts["attempts"] == {"test": 48 * 12}
    assert db.counts["trials"] == {"test": 108 * 4}
    assert db.counts["replies"] == {"train": 1152}
    assert db.counts["launches"] == {"train": 5760}
    actual = dataset.recover(dest, tmp_path / "retrieved", pin)
    assert actual["counts"]["sessions"] == 48
    assert actual["models"] == summary["models"]
    assert actual["selection"] == sha and actual["controls"] == control
    assert not list((tmp_path / "retrieved").rglob("*.safetensors"))
    with pytest.raises(ValueError, match="Different snapshot"):
        dataset.recover(dest, tmp_path / "bad", "0" * 64)
    one = next(db.batches("edits", "test")).to_pylist()
    assert any(v["prompt"] is None for v in one)
    assert all(v["probabilities"] is None for v in one)
    sample = next(db.batches("receipts", "train", take=1)).to_pylist()[0]
    changed = dict(sample, file="../../escaped.json")
    with pytest.raises(ValueError, match="unexpected|Unexpected"):
        evidence.recover(
            pa.Table.from_pylist([changed], schema=evidence.SCHEMA), tmp_path / "x", tmp_path / "y"
        )
    assert not (tmp_path / "escaped.json").exists()


def test_action_replay_requires_real_probabilities():
    d = tape(draws=4, seed=contest.cfg()["seed"], step=0)
    sample = dict(probabilities=d.probabilities.tolist(), codes=d.codes, lengths=d.lengths.tolist())
    assert len(experience.action_check(sample, 0)) == 48
    sample["probabilities"][0][0][0] = -0.1
    with pytest.raises(ValueError, match="distribution"):
        experience.action_check(sample, 0)
    with pytest.raises(ValueError):
        evidence.verify_bytes("file.answer.json.gz", b"")
    with pytest.raises(ValueError, match="JSON"):
        evidence.verify_bytes("arbitrary.py", json.dumps(sample).encode())
