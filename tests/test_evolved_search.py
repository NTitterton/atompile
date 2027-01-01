"""Exercise the generation ledger, replay and finalist audit without opening new force labels."""

import json
from copy import deepcopy

import pytest

pytest.importorskip("scipy")
from scripts.workshop import evolving_paths as run

g, s = run.engine, run.study


def test_private_round_identity(tmp_path):
    work = tmp_path / "rounds"
    book = dict(reader={})
    tag = run.rollout_id("measure", "f" * 64, book, s.STARTS[0], "field", 1)
    value = {"round": 1}
    with run.lock(work):
        assert run.read(work, tag, require=False) is None
        run.write_step(work, tag, value, 1)
        with pytest.raises(ValueError):
            run.write_step(work, tag, value, 1)
    with run.lock(work, verify=True):
        assert run.read(work, tag) == value
        with pytest.raises(ValueError):
            run.read(work, dict(tag, starts="a" * 64))
    file = run.location(work, tag)
    data = json.loads(file.read_bytes())
    data["value"]["round"] = 2
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        run.read(work, tag)
    with pytest.raises(ValueError):
        run.budget(work, float("inf"), 1)


def test_proposed_step_chemistry():
    stock = s.stock()
    start = stock.roots[s.STARTS[0]]
    ids = start["removed"]
    _, moves, formula = g.menu(stock, s.STARTS[0], "shuffle", 1, start)
    assert not formula and len(moves) == 130
    anchor = start["carbon_sha256"]
    ledger = {}
    initial = next(g.proposals(stock, start, moves, {anchor}, ledger, formula))
    plan, new = initial
    assert plan["novel"] == stock.witness(new) and len(new) == 1195
    move = g.p.Exchange(tuple(plan["remove"]), tuple(plan["fill"]))
    sites, variant = g.p.realize(ids, move)
    assert sites.tolist() == new
    assert plan["caps"] == len(variant.caps) and g.p.composition(variant.part) == stock.counts
    assert s.cut.edge.stamp(new) == plan["carbon_sha256"]
    assert plan["parent"] == anchor and plan["estimate"] is None
    assert ledger["tried"] == 1
    second = next(
        g.proposals(stock, start, moves, {anchor, plan["carbon_sha256"]}, ledger, formula)
    )
    assert second[0]["rank"] > plan["rank"] and ledger["skipped"]["repeated"] == 1


def test_irreversible_edits_are_charged_to_the_menu(monkeypatch):
    stock = s.stock()
    root = s.STARTS[0]
    parent = stock.roots[root]
    _, moves, est = g.menu(stock, root, "shuffle", 1, parent)
    info = {}
    first = next(g.proposals(stock, parent, moves, set(), info, est))[0]
    chosen = moves[first["rank"]]
    monkeypatch.setattr(g.p, "choices", lambda _: [])
    assert not list(g.proposals(stock, parent, [chosen], set(), info, est))
    assert info["skipped"] == {"irreversible": 1} and info["tried"] == 0


def test_public_menus_on_published_roots_only(monkeypatch):
    # Guard against accidentally revealing a descendant during proposal development.
    stock = s.stock()
    root = s.STARTS[-1]
    parent = stock.roots[root]

    def deny(*args):
        pytest.fail("A new stiffness solve was attempted")

    monkeypatch.setattr(g.old, "stiffness", deny)
    first = set()
    for arm in s.ARMS:
        seen = {parent["carbon_sha256"]}
        batch, positions = g.generation(stock, root, arm, 1, [parent], seen)
        assert len(positions) == 32 and len(seen) == 33
        info = batch["menus"][0]
        assert info["available"] == 407 and info["novel"] == 80
        assert sum(info["skipped"].values()) + 32 == info["examined"]
        for row, ids in zip(batch["proposals"], positions, strict=True):
            assert "k_A2" not in row and "margin" not in row
            assert row["novel"] == stock.witness(ids) and row["novel"]
            assert row["carbon_sha256"] == s.cut.edge.stamp(ids)
        first |= seen - {parent["carbon_sha256"]}
    assert len(first) > 32


@pytest.mark.skipif(not s.ROOTS.is_file(), reason="Register both first action lists")
def test_initial_menus_and_checkpoint_order(monkeypatch):
    stock = s.stock()
    book = run.input_book(run.digest(s.ROOTS))
    assert book["stock_sites"] == 525
    frozen = book["roots"]
    assert [v["census"]["tried"] for v in frozen.values()] == [65, 67, 78, 70]
    calls = []

    def fake_solve(stock, arm, row, ids):
        assert s.cut.edge.stamp(ids) == row["carbon_sha256"]
        calls.append(row["carbon_sha256"])
        stiffness = [110.0] * 4
        return dict(row, k_A2=stiffness, margin=s.margin(stock.features, stiffness))

    def proposal(stock, k, a, depth, parents, seen):
        assert depth == 1
        batch = frozen[k]["arms"][a]
        prior = frozenset(parents[0]["removed"])
        return batch, [
            sorted(s.step(stock, prior, x["remove"], x["fill"])) for x in batch["proposals"]
        ]

    monkeypatch.setattr(g, "solve", fake_solve)
    monkeypatch.setattr(g, "generation", proposal)
    monkeypatch.setattr(s, "ROUNDS", 1)
    monkeypatch.setattr(s, "stock", lambda: stock)
    data = {root: {} for root in s.STARTS}
    for root in s.STARTS:
        for arm in s.ARMS:
            local = {}

            def evolve(reverse, root=root, arm=arm, local=local):
                return g.evolve(
                    stock, book, root, arm, reverse, local.get, local.__setitem__, lambda *_: None
                )

            baseline = evolve(False)
            assert evolve(False) == baseline
            local.clear()
            assert evolve(True) == baseline
            assert len(calls) == 64 and calls[:32] == calls[32:][::-1]
            calls.clear()
            data[root][arm] = baseline
    report, ids = s.review("synthetic", book, data)
    assert report["trials"] == 256 and report["finalists"] == len(ids)
    assert all(stock.witness(v) for v in ids.values())
    other = deepcopy(data)
    row = other[s.STARTS[0]]["field"][0]["children"][0]
    row["margin"] += 1
    with pytest.raises(ValueError):
        s.review("synthetic", book, other)
    row["novel"] = []
    with pytest.raises(ValueError):
        s.review("synthetic", book, other)
    del data[s.STARTS[0]]["field"]
    with pytest.raises(ValueError):
        s.review("synthetic", book, data)


@pytest.mark.skipif(not s.SEARCH.is_file(), reason="Wait for the two full searches")
def test_full_search():
    doc, finalists = s.locked(run.digest(s.SEARCH))
    assert doc["trials"] <= 3072 and 7 <= len(finalists) <= 56
    assert sum(x["attempts"] for x in doc["totals"].values()) == doc["trials"]
    assert doc["finalists"] == len(finalists)
    assert set(doc["advantage"]) == set(s.STARTS)
    with pytest.raises(ValueError):
        s.locked("a" * 64)
