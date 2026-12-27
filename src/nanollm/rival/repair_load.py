"""Compare the already deployed repairs under stationary torque loading."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

from atompile.fetch import digest

from . import game, loading, repair, repair_results, seat_results

CONFIG = game.ROOT / "configs/repair-load.json"
PIN = "dda4ff3976a1dd56b3a8fa8546d655c02cbe4ff897b31e789ef62978bac035ed"
CONTROLS = Path("reports/repairs-selection.json")
ROOT = Path("runs/repair-load")


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Expected registered repair and load comparison")
    cfg = json.loads(CONFIG.read_bytes())
    if cfg["static"] != loading.PIN or cfg["controls"] != repair.PIN:
        raise ValueError("Different force or control parameters")
    return cfg


def schedule(main, controls):
    cfg = settings()
    count = cfg["sessions"]
    players = cfg["players"]
    if len(main) < count or len(controls) < count or count % len(game.openings()):
        raise ValueError("Incomplete repair cohorts")
    challenges = []
    designs = []
    jobs = []
    calls = []
    for i in range(count):
        opening, _, changed = repair.assignment(i)
        if main[i]["opening"] != opening.program or controls[i]["opening"] != opening.program:
            raise ValueError("Different opening in repair session")
        # The AIREBO field has its own diameters. Angular speed is undefined at rest.
        challenges.append(asdict(replace(changed, pitch=0.0, diameter=0.0)))
        ids = {}
        for arm in players:
            source = controls if arm in ("readings", "rule") else main
            design = game.Build(*source[i][arm]).program
            if design not in designs:
                designs.append(design)
            ids[arm] = designs.index(design)
        active = {name: [] for name in players}
        for sign in cfg["directions"]:
            for j in dict.fromkeys(ids.values()):
                tags = [tag for tag in players if ids[tag] == j]
                for tag in tags:
                    active[tag].append(len(jobs))
                jobs.append(
                    dict(
                        core=cfg["core_a"],
                        installation=i,
                        sign=sign,
                        candidate=j,
                        labels=[f"{i:03}/{t}" for t in tags],
                    )
                )
        calls.append(active)
    return dict(challenges=challenges, designs=designs, jobs=jobs, calls=calls)


def plan(sha, controls):
    from nanollm.workshop import assess, study

    if settings()["supervised_and_league"] != study.PIN:
        raise ValueError("Different repair model")
    main = assess.locked(assess.SEAL, sha)
    other = repair_results.locked(CONTROLS, controls)
    return dict(
        protocol=PIN,
        schema=loading.identity(),
        source=digest(Path(__file__)),
        selection=sha,
        controls=controls,
        study=schedule(main["builds"], other["builds"]),
    )


def pairs(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Expected complete matched sessions")
    record = dict(both=0, first_only=0, second_only=0, neither=0)
    for x, y in zip(a, b, strict=True):
        key = ("both" if y else "first_only") if x else ("second_only" if y else "neither")
        record[key] += 1
    return record


def describe(study, results):
    if len(results) != len(study["jobs"]):
        raise ValueError("Missing static load observation")
    players = settings()["players"]
    summary = {}
    ordered = {}
    held = {}
    used = set()
    for tag in players:
        group = []
        for i, lookup in enumerate(study["calls"]):
            for j, sign in zip(lookup[tag], settings()["directions"], strict=True):
                job = study["jobs"][j]
                if (
                    job["installation"] != i
                    or job["sign"] != sign
                    or f"{i:03}/{tag}" not in job["labels"]
                ):
                    raise ValueError("Wrong signed installation")
                used.add(j)
                group.append(results[j])
        ordered[tag] = group
        yes = [r["accepted"] for r in group]
        held[tag] = [a and b for a, b in zip(yes[::2], yes[1::2], strict=True)]
        summary[tag] = dict(
            positive=sum(yes[::2]), negative=sum(yes[1::2]), **seat_results.subset(group)
        )
    if used != set(range(len(results))) or len(study["calls"]) != settings()["sessions"]:
        raise ValueError("Missing deployment or extra trial")

    def difference(other):
        return dict(
            same_build=sum(x["league"] == x[other] for x in study["calls"]),
            paired_sessions=pairs(held["league"], held[other]),
            signed_tests=seat_results.difference(ordered["league"], ordered[other]),
        )

    return dict(
        physical=seat_results.subset_physical(results),
        sessions=len(study["calls"]),
        counts=summary,
        both_signs=held,
        primary=difference("sft"),
        other={t: difference(t) for t in players if t not in {"sft", "league"}},
    )
