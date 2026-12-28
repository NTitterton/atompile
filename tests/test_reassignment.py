"""Check the committed action matrix separately from the fine motor outcomes."""

import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile import guide
from atompile import reassignment as a
from atompile.snapshot import Snapshot
from nanollm.rival import game
from nanollm.workshop import motor_reassignment as re


@pytest.fixture(scope="module")
def study():
    return re.plans(re.live.play.read(re.live.SEAL))


def test_missing_measurements_cover_exactly_113_combinations(study):
    prior, more, full = study
    assert [len(plan["cases"]) for plan in study] == [96, 82, 96]
    assert [sum(len(r["builds"]) for r in plan["cases"]) for plan in study] == [210, 113, 272]

    def mark(plan):
        return [
            [[(tuple(c["installation"]), tuple(b))] * 4 for b in c["builds"]] for c in plan["cases"]
        ]

    recorded, fresh = mark(prior), mark(more)
    joined = list(re.join(full, prior, recorded, more, fresh))
    assert joined == mark(full)
    with pytest.raises(ValueError, match="Incomplete|shorter"):
        list(re.join(full, prior, recorded, more, fresh[:-1]))
    altered = copy.deepcopy(more)
    altered["cases"][0]["installation"][0] += 1
    with pytest.raises(ValueError, match="Different installation"):
        list(re.join(full, prior, recorded, altered, fresh))
    altered = copy.deepcopy(more)
    i = altered["cases"][0]["request"]
    altered["cases"][0]["builds"][0] = prior["cases"][i]["builds"][0]
    with pytest.raises(ValueError, match="Repeated measurement"):
        list(re.join(full, prior, recorded, altered, fresh))


def fixture(plan):
    panels, members, measurements = [], [], []
    for i, c in enumerate(plan["cases"]):
        name = f"assignment.{i:04}"
        for arm, lanes in c["groups"].items():
            for j, n in enumerate(lanes):
                members.append(dict(id=name, arm=arm, lane=j, candidate=n))
        for n, m in enumerate(c["builds"]):
            ok = n == c["groups"]["motor"][0]
            p = dict(id=name, candidate=n)
            panels.append(
                dict(
                    **p,
                    build=asdict(game.Build(*m)),
                    installation=asdict(game.Installation(*c["installation"])),
                    grade=1.0 if ok else 0.0,
                    passed=4 if ok else 0,
                )
            )
            for key in a.c.CASES:
                measurements.append(
                    dict(
                        **p,
                        case=key,
                        admissible=ok,
                        credit=float(ok),
                        positive_work_ev=1.0,
                        load_work_ev=float(ok),
                        delta_energy_ev=0.0,
                        ideal_work_ev=1.0,
                    )
                )
    return dict(members=members, panels=panels, measurements=measurements)


class Examples:
    def __init__(self, plan):
        self.items = fixture(plan)

    def batches(self, k, split):
        assert split == "assignment"
        yield from pa.Table.from_pylist(self.items[k][::-1]).to_batches(max_chunksize=47)


def test_perfect_matching_is_better_than_reassignment(study):
    db = Examples(study[2])
    results = a.summarize(db)
    expected = 0
    for c in study[2]["cases"]:
        expected += c["groups"]["assigned"].count(c["groups"]["motor"][0])
    assert results["score"]["motor"] == 1.0
    assert results["score"]["expected"] == pytest.approx(expected / (96 * 16))
    assert results["score"]["delta"] == pytest.approx(1 - expected / (96 * 16))
    assert results["complete"] == results["pass_rate"] == results["mean_credit"] == results["score"]
    assert results["permutation"]["at_least"] == 0
    assert results["permutation"]["mean"] == pytest.approx(results["score"]["expected"], abs=0.003)
    assert np.mean([s["score"]["delta"] for s in results["by_opening"]]) == pytest.approx(
        results["score"]["delta"]
    )
    assert results["rule"]["estimates"]["score"]["delta"] == pytest.approx(49 / 96)


def test_constant_assignment_preserves_every_score():
    same = np.broadcast_to(np.arange(96).reshape(6, 16, 1) / 96, (6, 16, 16))
    stats = a.shuffle(same)
    assert stats["at_least"] == 8192
    assert stats["interval"] == pytest.approx([same.mean()] * 2)
    with pytest.raises(ValueError, match="six complete"):
        a.shuffle(same[:-1])


@pytest.mark.parametrize(
    "damage", ["missing", "work", "edited", "lane", "extra", "duplicate", "case", "draw"]
)
def test_refuse_unmatched_outcomes(study, damage):
    db = Examples(study[2])
    m, p, t = [db.items[k] for k in a.TABLES]
    if damage == "missing":
        m.pop()
    if damage == "work":
        t[0]["load_work_ev"] = 0.5
    if damage == "edited":
        p[0]["build"]["clock"] = 20
    if damage == "lane":
        m[0]["candidate"] = 1
    if damage == "extra":
        t[0]["candidate"] = 42
    if damage == "duplicate":
        m.append(m[0])
    if damage == "case":
        t.pop()
    if damage == "draw":
        p[0]["installation"]["start"] += 1
    with pytest.raises(ValueError):
        a.summarize(db)


def test_reproduce_real_assignments_from_public_tables():
    name = "motor-league"
    folder = Path("artifacts/experiments") / name
    entry = guide.read()["editions"].get(name)
    if entry is None or not (folder / "manifest.json").is_file():
        pytest.skip("Install Motor League to validate the public assignment results")
    db = Snapshot(folder, sha256=entry["manifest"])
    got = a.summarize(db)
    expected = json.loads(Path("reports/motor-reassignment.json").read_bytes())["results"]
    for key in ("score", "pass_rate", "complete", "mean_credit"):
        assert got[key] == pytest.approx(expected[key], abs=1e-12)
        for actual, original in zip(got["by_opening"], expected["by_opening"], strict=True):
            assert actual[key] == pytest.approx(original[key], abs=1e-12)
        estimates = got["rule"]["estimates"][key]
        for field, value in expected["rule"]["estimates"][key].items():
            assert estimates[field] == pytest.approx(value, abs=1e-12)
    assert got["permutation"]["at_least"] == 873
    assert got["permutation"]["interval"] == pytest.approx(
        expected["permutation"]["interval"], abs=1e-12
    )
