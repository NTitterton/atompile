"""Keep physical order, exact integer controls and the two guided decoders distinct."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import bounded_choices as g
from nanollm.workshop import bounded_players as p


def example(large=False):
    name = "5" * 64
    table = [
        [-1, [12, 13], 20, 250, 23, 10],
        [-1, [13, 14], 30, 260, 24, 20000],
        [1, [1, 2], 35, 257, 19, 13704122550 if large else 3050],
    ]
    chains = sorted(table, key=lambda x: g.api.order(name, x[0], x[1]))
    pairs = [[chains.index(v), chains.index(table[2])] for v in table[:2]]
    rows = [dict(id="gear", parent=name, pairs=pairs, chains=chains, screen="++")]
    panel = g.b.catalog(rows)
    count = len(panel.labels)
    raw = {k: np.zeros((count, n), dtype=np.float32) for k, n in g.READS.items()}
    for key in raw:
        if key.startswith("guided-league"):
            raw[key][panel.index[0, pairs[1][0]], 0] = 100
    return rows, raw


@pytest.mark.parametrize("large", [False, True])
def test_order_and_limiter(large):
    rows, raw = example(large)
    assert len(g.READS) == 26 and sum(g.READS.values()) == 94
    assert len(g.DESIGNERS) == 29 and len(g.TESTERS) == 6
    payload = {k: g.encode(raw, 3) for k in g.WAYS}
    receipt, _ = g.compare(rows, payload)
    assert not any(r["different"] for r in receipt["policy_differences"].values())
    assert receipt["estimate"] == [0]
    for result in receipt["answers"].values():
        votes = result["designers"]
        assert votes["prior"] == [0]
        for seed in g.b.SEEDS:
            assert votes[f"guided-league-{seed}"] == [1]
            assert votes[f"post-league-{seed}"] == votes[f"bounded-league-{seed}"] == [0]
    g.verify(rows, payload, receipt)
    bad = deepcopy(receipt)
    bad["answers"]["unshared"]["designers"]["prior"] = [1]
    with pytest.raises(ValueError):
        g.verify(rows, payload, bad)
    wrong = deepcopy(payload)
    wrong["shared"].pop(next(iter(g.TESTERS)))
    with pytest.raises(ValueError):
        g.compare(rows, wrong)


def test_loading_different_seeds(monkeypatch, tmp_path):
    trained = tmp_path / "bounded"
    trained.mkdir()
    original, loads = [], []

    def guided(folder, receipt):
        def add(agent, branch, role, seed):
            original.append((branch, role, seed))

        return add

    record = dict(seeds=dict(bounded={str(s): {} for s in g.b.SEEDS}), prefix=dict(sha256="abc"))
    monkeypatch.setattr(p.p, "adapters", guided)
    monkeypatch.setattr(p.fit, "read", lambda f: record)
    monkeypatch.setattr(p.b, "confirm", lambda *args: None)
    monkeypatch.setattr(p.r.previous, "reload_weights", lambda model, path: loads.append(path))
    load = p.load_both(tmp_path, trained, {}, dict(run=record))
    for name, triple in g.q.ROLES.items():
        load(None, *triple)
        branch, role, seed = triple
        if branch == "isolated":
            assert loads[-1] == trained / f"bounded-{seed}" / f"{role}.safetensors"
            assert g.translate(name) == f"bounded-{role}-{seed}"
        else:
            assert original[-1] == triple
    assert len(set(original)) == len(set(loads)) == 12
    with pytest.raises(ValueError):
        load(None, "post", "direct", g.b.SEEDS[0])


def test_published():
    if not p.PICKS.exists():
        pytest.skip("Before transfer nominations")
    doc, rows, _, _ = p.locked(p.digest(p.PICKS))
    assert len(rows) == 96
    assert doc["readouts"] == 188 * doc["distinct"]
