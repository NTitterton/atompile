"""No outcome-dependent matching or menu leakage."""

from collections import Counter
from copy import deepcopy

import pytest

from atompile import paired_supports as p


def test_settings():
    cfg = p.settings()
    assert cfg["layouts"] == 902 and cfg["proposals"] == 25492
    assert cfg["mass_mDa"] == 121998151 and p.HOLDOUT == 15
    assert p.FLOOR == -1_000_000_000


def test_full_batches_and_matched_training_order():
    n = 8 * 18
    for seed in p.SEEDS:
        for epoch in range(4):
            a = p.order(n, seed, epoch, "league")
            b = p.order(n, seed, epoch, "fixed")
            assert a == b and a != p.order(n, seed, epoch, "supervised")
            assert sorted(i for batch in a for i in batch) == list(range(n))
            assert all(len(batch) == 16 for batch in a)
    for count in (0, 19, 2050, 2064):
        with pytest.raises(ValueError):
            p.order(count, p.SEEDS[0], 0, "league")
    for shift in (True, -1, 4, 1.0):
        with pytest.raises(ValueError):
            p.sequence(shift)
    assert all({v[i] for v in map(p.sequence, p.SHIFTS)} == set(p.SHIFTS) for i in range(4))


def test_pair_and_drop():
    keys = [(i, 8, 9, 10, 12) for i in range(7)]
    g = {k: set(range(5)) for k in keys}
    g[keys[0]] = {2, 3}
    g[keys[1]] = {7, 8, 9, 10}
    rows, counts = p.match(g, "train", 4)
    assert counts["pairs"] == counts["retained"] == len(rows) == 2
    assert counts["unmatched"] == 2 and counts["can_choose"] == 6
    assert len({v for a, b, _ in rows for v in (a, b)}) == 4
    for a, b, m in rows:
        assert len(set(m)) == 4 and set(m) <= g[a] & g[b]
    assert (rows, counts) == p.match(dict(reversed(g.items())), "train", 4)
    with pytest.raises(ValueError):
        p.match(g, "test", 2)
    with pytest.raises(ValueError):
        p.match(g, "train", 3)


def test_every_anchor_prefers_the_most_different_compatible_draft():
    keys = [(0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (0, 1, 2, 3, 10), (5, 6, 7, 8, 11)]
    pairs, _ = p.match({k: {0, 1, 2, 3} for k in keys}, "train", 2)
    assert all(set(a).isdisjoint(b) for a, b, _ in pairs)


def test_labels_for_one_partition_only():
    f = dict(
        k_A2=[1.0] * 4,
        angles_mdeg={a + sign: v for a in p.AXES for sign, v in (("+", 32.0), ("-", 36.0))},
    )
    train = dict(id="train-000-0", removed=[0, 1, 2, 3, 4], menu=[3, 0, 1, 2])
    test = dict(id="test-000-0", removed=[1, 2, 3, 4, 15], menu=train["menu"])
    data = [
        dict(paths=train["removed"] + [i], status="eligible", k_A2=[1.0] * 4, margin=4 * p.SCALE)
        for i in range(4)
    ]
    data.extend({"paths": test["removed"] + [i]} for i in range(4))
    labels = p.labels(data, [train], f, "train")
    assert labels == [dict(id=train["id"], margins=[[4 * p.SCALE] * 4] * 4)]
    with pytest.raises(ValueError, match="Mixed labels"):
        p.labels(data, [train, test], f, "train")
    data[0].update(k_A2=None, margin=None)
    assert p.targets(f, data[0]) == [p.FLOOR] * 4
    data[0].update(k_A2=[0.5, 1.0, 1.0, 1.0], margin=-32 * p.SCALE)
    assert p.targets(f, data[0]) == [p.FLOOR] + [4 * p.SCALE] * 3
    data[0]["status"] = "imbalance"
    with pytest.raises(ValueError):
        p.targets(f, data[0])


def test_data_independent_matching():
    f = dict(chains=[[0, list(range(8))] for _ in range(97)])
    with pytest.raises(ValueError):
        p.layouts(f, [([0, 1, 2, 3, 4, 5], True)] * 2)
    with pytest.raises(ValueError):
        p.layouts(f, [([0, 1, 2, 3, 4, 5], True)])


@pytest.mark.skipif(not p.QUESTIONS.is_file(), reason="Waiting for matched menus")
def test_public_packet(monkeypatch):
    def no_inventory(*args, **kwargs):
        pytest.fail("Consulted the scored spring inventory")

    monkeypatch.setattr(p.inventory, "locked", no_inventory)
    q, t = p.locked(p.digest(p.QUESTIONS), p.digest(p.TRAINING))
    train, test = q["panels"]["train"], q["panels"]["test"]
    assert len(t["training"]) == len(train)
    assert all(15 in row["removed"] for row in test)
    assert all(15 not in row["removed"] for row in train)
    assert all(n == 1 for n in Counter(tuple(x["removed"]) for x in train + test).values())
    for k in ("train", "test"):
        rows = q["panels"][k]
        assert all(a["menu"] == b["menu"] for a, b in zip(rows[::2], rows[1::2], strict=True))
    fake = deepcopy(t)
    fake["training"][0]["id"] = test[0]["id"]
    with pytest.raises(ValueError):
        p.validate(q, fake)
