"""Tests of action ties, agreement, label provenance and the physical crossing counts."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import mounting_labels as labels
from nanollm.workshop import mounting_repeats as study
from nanollm.workshop import repeat_report as report
from nanollm.workshop import shim_archive as db
from nanollm.workshop import shims


@pytest.fixture(scope="module")
def fake():
    rng = np.random.default_rng(124301)
    games = []
    for name in labels.SIZES:
        for i in study.indices(name):
            site = shims.sites()["train"][i]
            by_build = {
                b: dict(passed=rng.integers(0, 2, 8).tolist(), work=0.0)
                for b in shims.choices(site)
            }
            entries = [by_build[b] for b in shims.choices(site)]
            games.append(db.game_row(name, i, site, entries))
    return games


def test_recovers_whole_games_and_all_sites(fake):
    report.verify_comparison()
    assert len(fake) == 640
    groups = labels.organize(fake)
    stats = labels.aggregate(groups)
    assert len(stats["paired"]) == 7
    targets = list(labels.labels(groups))
    assert [r["id"] for r in targets] == [f"train.{j:04d}" for j in range(4, 132)]
    assert [r["extended"] is None for r in targets] == [False] * 64 + [True] * 64
    assert stats["stability"]["short"]["entries"] == 6144
    assert stats["paired"]["resolution-quarter"]["torque"]["distinct"] == 3048
    assert stats["paired"]["resolution-long"]["sites"] == 64
    assert stats["paired"]["long-deep"]["speed"]["distinct"] == 1512
    loss = []
    for r in targets:
        i = int(r["id"].split(".")[1])
        first = groups["resolution"][i]["score"]
        second = groups["quarter"][i]["score"]
        winners = [j for j, s in enumerate(first) if s == max(first)]
        loss.append(max(second) - sum(second[j] for j in winners) / len(winners))
    assert stats["primary"]["mean"] == pytest.approx(sum(loss) / 128)


def test_coarse_does_not_change_the_targets(fake):
    old = list(labels.labels(labels.organize(fake)))
    change = deepcopy(fake)
    change[0]["passed"] = [[0] * 8 for _ in range(6)]
    change[0]["score"] = [0.0] * 6
    assert old == list(labels.labels(labels.organize(change)))


def game(row, passed):
    return dict(row, passed=passed, score=[sum(g) / 16 + 0.5 * all(g) for g in passed])


def test_shared_winner_mixed_labels_and_ties(fake):
    initial = [[1] * 8] * 2 + [[0] * 8] * 4
    new = [[1] * 8, [1] * 6 + [0, 0]] + [[0] * 8] * 4
    group = [game(fake[0], g) for g in (initial, new)]
    target = labels.target(group)
    assert target["winners"] == ["A"]
    assert target["agreement"][1] == [1] * 6 + [-1, -1]
    assert target["agreement"][4] == [0] * 8
    assert target["minimum"][:2] == [1, 0.375] and target["maximum"][:2] == [1, 1]
    stats = labels.compare(group[:1], group[1:])
    assert stats["best_retained"]["mean"] == 0.5
    assert stats["loss"]["mean"] == stats["loss"]["low"] == stats["loss"]["high"] == 0.3125
    assert stats["torque"]["lost"] == 2 and stats["complete"]["lost"] == 1


@pytest.mark.parametrize(
    "damage", ["missing", "duplicate", "panel", "index", "pair", "mount", "pass", "site"]
)
def test_invalid_join(fake, damage):
    edited = deepcopy(fake)
    if damage == "missing":
        edited.pop()
    if damage == "duplicate":
        edited.append(edited[0])
    if damage == "panel":
        edited[0]["stage"] = "test"
    if damage == "index":
        edited[5]["id"] = "train.0000"
    if damage == "pair":
        edited[450]["prompt"] = "different"
    if damage == "mount":
        edited[42]["machines"][2]["clock"] = 4
    if damage == "pass":
        edited[171]["passed"][3][3] = 2
    if damage == "site":
        for i, row in enumerate(edited):
            if row["id"].endswith(".0005"):
                edited[i] = dict(edited[i - 1], id=row["id"])
    with pytest.raises(ValueError):
        labels.organize(edited)


def test_horizon_counts():
    rows = [
        dict(
            early=a,
            late=b,
            requested_steps=60,
            first_support=k,
            first_clearance=None,
            first_phase=None,
            status=status,
        )
        for a, b, k, status in [
            (1.0, 0.89, 0, "completed"),
            (1.11, 1.1, 20, "completed"),
            (0.9, 1.1, 21, "completed"),
            (0.8, 0.7, None, "completed"),
            (0.94, None, None, "slipped"),
            (None, None, None, "unseated"),
        ]
    ]
    z = report.describe(rows)
    assert z["physical"] == 6 and z["unseated"] == 1 and z["first_window"] == 5
    assert z["both"] == 4 and z["both_in"] == z["both_out"] == z["lost"] == z["recovered"] == 1
    assert z["first_crossings"]["support"] == dict(through_16=2, after_16=1)


class RepeatedTables:
    def __init__(self, games):
        import pyarrow as pa

        from nanollm.workshop import repeat_archive as edition

        panels = labels.organize(games)
        self.windows = []
        for key in ("long", "deep"):
            for row in panels[key].values():
                for j in sorted(set(row["candidate"])):
                    for case in labels.game.CASES:
                        self.windows.append(
                            dict(
                                id=row["id"],
                                candidate=j,
                                case=case,
                                status="completed",
                                steps=120,
                                requested_steps=120,
                                angles=[0.0, 1.0, 2.0, 5.0],
                                early=1.0,
                                late=1.0,
                                first_support=None,
                                first_phase=None,
                                first_clearance=None,
                            )
                        )
        self.items = dict(
            games=pa.Table.from_pylist(games, schema=db.GAMES),
            labels=pa.Table.from_pylist(list(labels.labels(panels)), schema=edition.TARGETS),
            windows=pa.Table.from_pylist(self.windows, schema=edition.WINDOWS),
        )

    def batches(self, key, split):
        assert split == "train"
        yield from self.items[key].to_batches(max_chunksize=123)


def test_minimal_replay(fake):
    from atompile import mounting_check as check

    tables = RepeatedTables(fake)
    summary = check.read(tables)
    assert summary["windows"]["deep"] == report.describe(
        [r for r in tables.windows if r["id"].startswith("deep.")]
    )
    assert summary["windows"]["long"]["both_in"] == 1512
    item = check.read(tables, 4, "F")
    assert item["request"] == labels.game.request(fake[0], "F")
    assert len(item["windows"]) == 8
    assert len(item["stages"]) == 6
    late = check.read(tables, 131, "D")
    assert not late["windows"] and late["extended"] is None
    assert len(late["stages"]) == 4
    for entry in (summary, item, late):
        check.show(entry)


def test_invalid_windows_and_site(fake):
    from atompile import cli
    from atompile import mounting_check as check

    w = RepeatedTables(fake).windows
    groups = labels.organize(fake)
    for rows in (
        w[1:],
        w + [w[0]],
        [dict(w[0], late=None), *w[1:]],
        [dict(w[0], first_support=121), *w[1:]],
        [dict(w[0], early=float("nan")), *w[1:]],
    ):
        with pytest.raises(ValueError):
            check.check_windows(rows, groups)
    for args in (
        ["--site", "0"],
        ["--site", "132"],
        ["--mounting", "B"],
        ["--request", "new.json"],
    ):
        with pytest.raises(ValueError, match="--site"):
            cli.run(cli.parser().parse_args(["mounting-repeats", *args]))
