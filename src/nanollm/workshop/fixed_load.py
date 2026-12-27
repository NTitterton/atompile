"""Common signed stationary tests for the four preselected gear programs."""

import json
from dataclasses import asdict, replace
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, loading
from nanollm.workshop import permanent

CONFIG = game.ROOT / "configs/fixed-load.json"
PIN = "9aa7cc5a8fdd240e590962f65586588afd27634c574df78377f65d2c7fe2360f"
ROOT = Path("runs/fixed-load")
PLAN = Path("reports/fixed-load-plan.json")
AUDIT = Path("reports/fixed-load-replay.json")


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different fixed gear test")
    cfg = json.loads(CONFIG.read_bytes())
    if cfg["settings"] != loading.PIN:
        raise ValueError("Different static criteria")
    return cfg


def schedule(doc, tests):
    cfg = settings()
    selected = tests[: cfg["count"]]
    roles = cfg["roles"]
    designs = [doc["deployments"][role] for role in roles]
    if len(set(map(tuple, designs))) != len(roles) or len(selected) != cfg["count"]:
        raise ValueError("Expected four distinct designs and the complete installation prefix")
    challenges = [asdict(replace(t, pitch=0.0, diameter=0.0)) for t in selected]
    jobs = []
    calls = []
    for i in range(len(selected)):
        paired = {role: [] for role in roles}
        for sign in cfg["directions"]:
            for j, role in enumerate(roles):
                paired[role].append(len(jobs))
                jobs.append(
                    dict(
                        installation=i,
                        sign=sign,
                        core=cfg["core_a"],
                        candidate=j,
                        labels=[f"{i:03}/{role}"],
                    )
                )
        calls.append(paired)
    return dict(roles=roles, designs=designs, challenges=challenges, jobs=jobs, calls=calls)


def plan(selection):
    cfg = settings()
    if selection != cfg["permanent"]:
        raise ValueError("Use the permanent deployment digest")
    doc = permanent.locked(permanent.SEAL, selection)
    panels = {name: permanent.panel(name, doc) for name in ("test", "refine", "endurance")}
    tests = panels["test"][2]
    n = cfg["count"]
    if any(cases[:n] != tests[:n] for _, _, cases in panels.values()):
        raise ValueError("Moving trials use different installations")
    return dict(
        protocol=PIN,
        schema=loading.identity(),
        source=digest(Path(__file__)),
        selection=selection,
        panels={k: fingerprint(v[0]) for k, v in panels.items()},
        study=schedule(doc, tests),
    )
