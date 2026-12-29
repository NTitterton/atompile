"""Exercise paired proposals and archival verification without a model or force tables."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from nanollm.workshop import combination_players as r


def setup_runs(tmp_path, monkeypatch, order):
    a = r.plays
    n = 6
    rng = np.random.default_rng(88440)
    values = rng.integers(0, 200, (n, 16, 4, 8))
    values[:, :, 0] = 90
    probes = [r.q.Feedback("0" * 16, 2, v) for v in values]
    cols = r.f.query.mapping(probes, order)
    raw = {
        k: torch.tensor(rng.normal(size=(n, a.p.width(k))), dtype=torch.float32)
        for k in a.p.PLAYERS
    }
    paths = [tmp_path / str(i) for i in range(2)]
    plan = dict(order=order, questions=n)
    context = dict(mode="test", order=order, columns=r.b.a.stamp(cols.tolist()), feedback="obs")
    for i, folder in enumerate(paths):
        folder.mkdir()
        path = folder / "scores.safetensors"
        r.p.save(raw, path)
        r.atomic_json(
            folder / "run.json",
            dict(
                **plan,
                prefix=dict(sha256="model", plan=context, seconds=2 + i, torch="1", cuda="2"),
                seconds=12 + i,
                scores=r.digest(path),
            ),
        )
    monkeypatch.setattr(r, "sealed", lambda *a: ({}, plan))
    monkeypatch.setattr(r, "prepare", lambda *a: (None, None, context, cols))
    monkeypatch.setattr(r.b, "observations", lambda *a: probes)
    monkeypatch.setitem(r.PICKS, order, tmp_path / "choices.json")
    monkeypatch.setitem(r.LOGITS, order, tmp_path / "scores.json.gz")
    return paths, probes, raw, cols


@pytest.mark.parametrize("order", r.q.ORDERS)
def test_paired(tmp_path, monkeypatch, order):
    paths, probes, raw, columns = setup_runs(tmp_path, monkeypatch, order)
    pin = r.record(paths, None, order, "obs", False)
    assert pin == r.record(paths, None, order, "obs", True)
    note, scores = r.locked(order, pin, "obs")
    assert note["picks"] == r.plays.decode({k: v.numpy() for k, v in raw.items()}, probes, order)[0]
    for k, v in raw.items():
        np.testing.assert_array_equal(scores[k], v.numpy())
    with pytest.raises(ValueError):
        r.verify_scores(scores, probes, order, np.roll(columns, 1, -1))
    with pytest.raises(ValueError):
        r.record([paths[0], paths[0]], None, order, "obs", True)
    altered = deepcopy(note)
    altered["runs"][0]["prefix"]["sha256"] = "changed"
    r.atomic_json(r.PICKS[order], altered)
    with pytest.raises(ValueError):
        r.locked(order, r.digest(r.PICKS[order]), "obs")
    x = paths[0] / "scores.safetensors"
    x.write_bytes(x.read_bytes() + b"extra")
    with pytest.raises(ValueError, match="inference"):
        r.proposals(paths, None, order, "obs")


def test_different_results():
    runs = [
        (
            dict(prefix=dict(plan={}, torch="version", cuda=None, sha256="hash")),
            dict(values=np.zeros((2, 2), np.float32)),
        )
        for _ in range(2)
    ]
    assert r.compare(runs)["values"] == [[0, 0], [0, 0]]
    for key in ("plan", "torch", "cuda", "sha256"):
        changed = deepcopy(runs)
        changed[0][0]["prefix"][key] = "other"
        with pytest.raises(ValueError, match="reproduce"):
            r.compare(changed)
    for z in [
        np.array([-0.0, 0.0, 0.0, 0.0], np.float32).reshape(2, 2),
        np.zeros((2, 2)),
        np.zeros(4, np.float32),
        np.eye(2, dtype=np.float32),
    ]:
        changed = deepcopy(runs)
        changed[0][1]["values"] = z
        with pytest.raises(ValueError, match="reproduce"):
            r.compare(changed)


def test_published():
    if any(not path.exists() for path in r.PICKS.values()):
        pytest.skip("Waiting for both submissions")
    seal = r.digest(r.b.OBS)
    book = r.b.sweep.verify_file(r.b.OBS, seal)
    plays = {k: r.locked(k, r.digest(v), seal) for k, v in r.PICKS.items()}
    probes = r.b.observations("test", seal)
    words, indices, probs = r.plays.entries(probes, book["controls"], plays)
    assert len(probes) == 480 and len(words) == 27 and len(indices) == len(probs) == 6
    assert len(r.source()) > 8
