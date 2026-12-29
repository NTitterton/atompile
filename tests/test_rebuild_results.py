"""Artificial score tables for fixed retries, blinded repeats and paired differences."""

from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest

from atompile import rebuild_choices as choices
from atompile import rebuild_results as q
from nanollm.gears.tournament import fingerprint
from nanollm.workshop import rebuild as r
from nanollm.workshop import rebuild_inputs as inputs
from nanollm.workshop import rebuild_report as report


def outcome(n):
    return dict(passed=[1] * n + [0] * (8 - n), work=0.0)


def tables(n=6):
    sets = {k: [] for k in q.STAGES}
    for i, site in enumerate(r.sites()["test"][:n]):
        y = 8 if i % 4 == 0 else 3
        coarse = [y, 8, 3, 3, 4, 6, 7]
        fine = [2, 3, 4, 5, 6, 7, 8] if y == 8 else [8, 0, 2, 3, 4, 5, 6]
        for key in q.STAGES:
            if i >= q.game.STAGES[key]:
                continue
            counts = coarse if key in ("screen", "refine") else fine
            menu = r.menu(site)
            labels = [outcome(counts[menu.index(b)]) for b in menu]
            sets[key].append(inputs.game_row(key, i, site, outcome(y), labels))

    def moves(reversed_bits):
        logits = {}
        choices = {}
        for role, seed in q.KEYS:
            key = q.key(role, seed)
            code = 0 if role in ("base", "league") else 1 if role == "supervised" else 2
            raw = np.zeros((n, 14 if role == "base" else 8 if role == "tester" else 6))
            if role == "base":
                raw[:, 13] = -10.0
            if role == "tester":
                code = 7
            values = []
            for i, row in enumerate(sets["screen"]):
                action = code
                if role == "league" and seed == q.SEEDS[2]:
                    action = 4
                if reversed_bits and code == 0 and role != "base" and row["score"][0] != 1:
                    action = 5
                if role != "tester":
                    raw[i, action] = 1.0
                values.append(action)
            logits[key] = raw.tolist()
            choices[key] = values
        return dict(logits=logits, choices=choices)

    screens = sets["screen"]
    proposals = dict(
        controls=dict(always_a=[0] * n, fixed=[0] * n, neighbors=[1] * n, feedback=[2] * n),
        observations=fingerprint(inputs.observations(screens)),
        observed=moves(False),
        swapped=moves(True),
    )
    proposals["unchanged_feedback"] = [i for i in range(n) if i % 4 == 0]
    final = inputs.deployment(screens, proposals)
    ledger = list(report.player_rows(screens, proposals, final))
    return sets, proposals, final, ledger


def test_finer_integration_cannot_reselect():
    groups, _, _, ledger = tables()
    decisions = q.read_decisions(groups["screen"], ledger[::-1])
    y = q.chosen_values(groups["test"], decisions)
    assert y["league"].shape == (3, 6)
    assert y["league"][:, 1].tolist() == [0.0, 0.0, 5 / 16]
    assert y["supervised"][:, 1].tolist() == [1.0, 1.0, 1.0]
    assert y["league"][:, 0].tolist() == [0.125, 0.125, 0.125]
    assert y["draft"].shape == (1, 6)
    assert np.array_equal(decisions.eligible, [False, True, True, True, False, True])
    assert decisions.picks("league")[:, 1].tolist() == [1, 1, 5]
    assert decisions.picks("league", "swapped")[:, 1].tolist() == [6, 6, 6]
    assert decisions.picks("league", "swapped")[:, 0].tolist() == [0, 0, 0]


def test_feedback_and_paired_statistics():
    groups, _, _, ledger = tables()
    d = q.read_decisions(groups["screen"], ledger)
    report = q.report(groups, d)
    screen, grade = map(report["panels"].get, ("screen", "test"))
    assert grade["policy_starts"] == screen["policy_starts"] == 80
    assert screen["swapped_inputs"] == 4
    assert grade["policies"]["league"]["regressed"] == [4, 4, 4]
    assert grade["policies"]["league"]["lost"] == [4, 4, 4]
    assert grade["hindsight"]["best_score"] == 1
    assert grade["hindsight"]["best_allowed_score"] < 1
    assert grade["tester"]["choices"] == [[0] * 7 + [6]] * 3
    assert grade["tester"]["greedy_failure"] == 1
    change = grade["feedback"]["league"]
    assert change["different_proposals"]["per_seed"] == [4, 4, 4]
    assert change["different_deployments"]["sites"] == 4
    assert change["observed_minus_swapped"]["mean"] < 0
    deltas = np.array(
        [0.0, (5 / 16) / 3 - 1, (5 / 16) / 3 - 1, (5 / 16) / 3 - 1, 0.0, (5 / 16) / 3 - 1]
    )
    boot = np.random.default_rng(2731602).integers(6, size=(8192, 6))
    lo, hi = np.percentile(deltas[boot].mean(1), [5, 95])
    assert report["primary"] == pytest.approx(dict(mean=deltas.mean(), low=lo, high=hi))
    paired = report["matched"]["test-refine"]["paired"]["league-supervised"]
    assert paired["before"] == report["primary"]
    assert paired["shift"]["mean"] == pytest.approx(paired["after"]["mean"] - deltas.mean())
    assert report["matched"]["test-endurance"]["paired"]["league-supervised"]["shift"] == dict(
        mean=0.0, low=0.0, high=0.0
    )
    assert grade["cuts"]["D-C"]["better"] == 6
    assert grade["cuts"]["F-E"]["same"] == 0


@pytest.mark.parametrize(
    "err",
    [
        "missing",
        "extra",
        "unknown",
        "site",
        "symbol",
        "role",
        "retry",
        "index",
        "score",
        "precision",
        "changed",
        "fixed",
        "proposal",
        "control",
        "physical",
    ],
)
def test_record_integrity(err):
    groups, _, _, ledger = tables()
    item = next(v for v in ledger if v["policy"] == "league" and v["id"] == "screen.0001")
    if err == "missing":
        ledger.pop()
    elif err == "extra":
        ledger.append(deepcopy(item))
    elif err == "unknown":
        item["variant"] = "exact"
    elif err == "site":
        item["id"] = "test.0001"
    elif err == "symbol":
        item["symbol"] = "F"
    elif err == "role":
        item["role"] = "tester"
    elif err == "retry":
        item["retry"] = False
    elif err == "index":
        item["installed"] = 0
    elif err == "score":
        item["logits"][3] = 10
    elif err == "precision":
        item["logits"][4] = 0.1
    elif err == "changed":
        same = next(v for v in ledger if v["variant"] == "swapped" and v["id"] == "screen.0000")
        same["logits"][0] = 2.0
    elif err == "fixed":
        rec = next(v for v in ledger if v["policy"] == "fixed")
        rec.update(action=3, symbol="D")
    elif err == "proposal":
        item["action"] = True
    elif err == "control":
        rec = next(v for v in ledger if v["policy"] == "feedback")
        rec["logits"] = [0.0] * 6
    elif err == "physical":
        item["candidate"] = 99
    with pytest.raises(ValueError):
        q.read_decisions(groups["screen"], ledger)


def test_exhaustive_small_reassignment():
    rng = np.random.default_rng(3)
    probs = rng.random((5, 6))
    active = np.array([True, False, True, True, True])
    probs[~active] = 0.3
    actions = rng.integers(6, size=(3, len(probs)))
    averages = q.reassigned(actions, active, probs)
    for j, row in enumerate(actions):
        vals = []
        for perm in permutations(row[active]):
            seq = row.copy()
            seq[active] = perm
            vals.append(probs[np.arange(len(probs)), seq])
        assert np.allclose(averages[j], np.mean(vals, 0))
    assert np.allclose(q.reassigned(actions, active & False, probs), probs[:, 0])


def test_matching_and_costs(monkeypatch):
    groups, proposals, keep, ledger = tables(26)
    for k, n in zip(q.STAGES, (26, 26, 12, 18), strict=True):
        groups[k] = groups[k][:n]
        monkeypatch.setitem(q.game.STAGES, k, n)
    q.validate_panels(groups)
    expected = {k: len(z) for k, z in groups.items()}
    assert len(ledger) == 30 * 26
    monkeypatch.setattr(inputs, "seal", lambda s, p: keep)
    monkeypatch.setattr(q, "check_rules", lambda *a: None)
    d, other = report.locked_choices(groups["screen"], None, proposals, keep)
    assert ledger == other
    out = q.report(groups, d)
    assert {k: j["sites"] for k, j in out["panels"].items()} == expected
    assert out["matched"]["test-endurance"]["sites"] == 18
    assert out["matched"]["test-refine"]["sites"] == 12
    assert out["panels"]["screen"]["policy_starts"] == keep["launches"]
    changed = deepcopy(groups)
    row = changed["test"][0]
    row["feedback"] = [0] * 8
    row["prompt"] = q.game.prompt(row["installation"], row["feedback"])
    with pytest.raises(ValueError, match="inputs"):
        q.validate_panels(changed)
    with pytest.raises(ValueError, match="matched"):
        q.compare(changed["test"], groups["endurance"], d)
    with pytest.raises(ValueError, match="panel"):
        q.validate_panels(dict(groups, refine=[]))


def test_duplicate_installation(monkeypatch):
    groups, *_ = tables()
    for k, rows in groups.items():
        monkeypatch.setitem(q.game.STAGES, k, len(rows))
        rows[1] = dict(rows[0], id=rows[1]["id"])
    with pytest.raises(ValueError, match="Duplicate"):
        q.validate_panels(groups)


def test_read_public_tables(monkeypatch):
    groups, _, _, records = tables()
    for k in q.STAGES:
        monkeypatch.setitem(q.game.STAGES, k, len(groups[k]))

    def fetch(db, table, split):
        assert db == "release" and split == "test"
        return iter(records if table == "decisions" else sum(groups.values(), []))

    monkeypatch.setattr(q.paired, "rows", fetch)
    data, d = q.read("release")
    assert data == groups
    assert d.tester["observed"].shape == (3, 6, 8)
    assert np.allclose(d.tester["observed"].sum(2), 1.0)
    assert d.tester["observed"][0, 0, 7] > 0.99


@pytest.mark.parametrize("role", q.PLAYERS)
def test_single_machine_replay(role, capsys):
    groups, _, _, ledger = tables()
    decisions = q.read_decisions(groups["screen"], ledger)
    seed = q.SEEDS[0] if role in q.LEARNED else None
    replay = choices.example(groups, decisions, 0, role, seed)
    assert replay["installed"] == "start" and replay["launches"] == 8
    assert replay["offer"] is None
    replay = choices.example(groups, decisions, 1, role, seed)
    assert replay["launches"] == 16
    assert (
        replay["measurements"]["test"]["installed"]["score"]
        == q.chosen_values(groups["test"], decisions)[role][0, 1]
    )
    choices.show_site(replay)
    out = capsys.readouterr().out
    assert "screen.0001" in out and "H16 mask 963" in out
    if role == "league":
        assert replay["installed"] == "A" and replay["tester"] == dict(
            action=7, drive="torque", case="cold_reverse"
        )
        assert replay["measurements"]["test"]["installed"]["passed"] == [0] * 8
        assert replay["measurements"]["test"]["changed_starts"] == list(range(8))
        swap = choices.example(groups, decisions, 1, role, seed, "swapped")
        assert swap["visible_feedback"] != swap["draft"]["passed"]
        assert swap["installed"] == "F"
        assert swap["measurements"]["screen"]["installed"]["score"] == 7 / 16
    elif role in q.game.METHODS:
        with pytest.raises(ValueError, match="variant"):
            choices.example(groups, decisions, 1, role, None, "swapped")


def test_rule_with_two_observations():
    x = tables(2)[0]["screen"][0]["installation"]
    a, b = outcome(3)["passed"], outcome(4)["passed"]
    assert choices.resolve(x, b, "F", a)["installed"] == "start"
    assert choices.resolve(x, a, "D", a[::-1])["installed"] == "start"
    assert choices.resolve(x, a, "F", b)["installed"] == "F"
    with pytest.raises(ValueError, match="Skip"):
        choices.resolve(x, [1] * 8, "A", b)
    with pytest.raises(ValueError, match="failed draft"):
        choices.resolve(x, b)
    with pytest.raises(ValueError, match="binary"):
        choices.resolve(x, [1] * 7, "D", b)


def test_public_cli_reads_and_exports(monkeypatch, tmp_path, capsys):
    import json

    from atompile import cli

    groups, _, _, ledger = tables()
    players = q.read_decisions(groups["screen"], ledger)

    class DB:
        sha256 = "a" * 64

    monkeypatch.setattr(
        choices.guide, "read", lambda: dict(editions=dict(rebuild=dict(manifest=DB.sha256)))
    )
    monkeypatch.setattr(choices, "Snapshot", lambda p, sha256: DB())
    monkeypatch.setattr(q, "read", lambda db: (groups, players))
    (tmp_path / "rebuild").mkdir()
    (tmp_path / "rebuild/manifest.json").write_text("{}")
    p = cli.parser()

    def run(*args):
        choices.run(p.parse_args(["rebuild", "--root", str(tmp_path), *args]))

    run()
    assert "paired 90%" in capsys.readouterr().out
    dest = tmp_path / "req.json"
    flags = ("--site", "1", "--policy", "league", "--request", str(dest), "--json")
    run(*flags)
    out = json.loads(capsys.readouterr().out)
    assert out["request"] == json.loads(dest.read_text())
    assert out["request"]["machine"] == groups["screen"][1]["machines"][1]
    with pytest.raises(FileExistsError):
        run(*flags)
    with pytest.raises(ValueError, match="--site"):
        run("--request", str(dest))
    with pytest.raises(ValueError, match="seed"):
        run("--policy", "fixed", "--site", "2", "--seed", str(q.SEEDS[2]))
    with pytest.raises(ValueError, match="model"):
        run("--policy", "neighbors", "--site", "0", "--swapped")
