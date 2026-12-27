"""Replay the selected training instruction with the extra continuous mutation removed."""

from __future__ import annotations

import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.workshop import examples

from . import game as g
from . import league, program

PLAN = g.ROOT / "configs/rivals-targets.json"
PIN = "3e22b83879a494e23339cbf2591b9301f603f0aec8b9b19d6f5f4c37ab6259ca"
REPORT = Path("reports/rivals-targets.json")


def settings():
    if digest(PLAN) != PIN or json.loads(PLAN.read_bytes())["source"] != g.PIN:
        raise ValueError("Different target controls")
    mode = g.settings()["training"]
    if mode["dt"] != 0.02 or mode["pitches"] != 16:
        raise ValueError("Expected the original control step")
    return mode


@dataclass(frozen=True)
class Trial:
    identity: str
    answer: str
    parent: g.Build
    winner: g.Build
    command: g.Build
    installation: g.Installation
    before: list
    after: list
    choice: int

    @property
    def reuse(self):
        if self.command == self.parent:
            return "parent"
        if self.command == self.winner:
            return "winner"
        return "new"

    def measured(self, result, mode):
        if self.reuse == "new":
            if not isinstance(result, list):
                raise ValueError("Missing direct measurement")
            return g.check(self.command, self.installation, mode, result)
        if result is not None:
            raise ValueError("Repeated control")
        return self.before if self.reuse == "parent" else self.after


def decode(item, source, mode):
    j = item["lane"]
    k = item["choice"]
    parent = g.Build(*item["parent"])
    action = program.Edit.parse(item["output"])
    commanded = action.apply(parent)
    installed = g.Build(*item["installed"][k])
    stress = g.Installation(*item["stress"])
    before = source["opening"][j]
    after = source["replies"][j * mode["children"] + k - 1] if k else before
    g.check(parent, stress, mode, before)
    g.check(installed, stress, mode, after)
    if (
        item["step"] != source["round"]
        or k != source["winners"][j]
        or commanded.program != item["commanded"][k]
        or action.fault != program.diagnosis(before)
        or parent.program != source["parents"][j]
        or stress.vector != source["challenge"]["selected"][j]
        or installed.program != source["next_parents"][j]
        or action.apply(parent, noise=item["jitter_z"][k]) != installed
    ):
        raise ValueError("Inconsistent teacher examples")
    return Trial(item["id"], item["output"], parent, installed, commanded, stress, before, after, k)


def measure(trials, mode, pool):
    subset = [r for r in trials if r.reuse == "new"]
    measured = g.matches(pool, [r.command for r in subset], [r.installation for r in subset], mode)
    values = {r.identity: v for r, v in zip(subset, measured, strict=True)}
    return [values.get(r.identity) for r in trials]


def location(root, seed, arm, step):
    return root / "targets" / str(seed) / arm / f"round-{step:03}.json.gz"


def replay(root, seed, arm, *, pool=None, reserve=10, limit=None):
    """The trainer never reads this output. Each record refers to its unchanged parent."""
    mode = settings()
    if (seed, arm) not in examples.units() or not math.isfinite(reserve) or reserve < 0:
        raise ValueError("Unexpected trajectory or reserve")
    training = root / "training"
    _, folder = league.locations(training, seed, arm)
    live = pool is not None
    tag = json.loads((folder / "run.json").read_bytes())["run"]
    if live and tag != league.identity():
        raise ValueError("Use the host that generated these measurements")
    _, labels = examples.examples(training, seed, arm)
    batch = len(g.openings())
    if limit is not None and not 1 <= limit <= mode["rounds"]:
        raise ValueError("Invalid rehearsal length")
    for step in range(limit or mode["rounds"]):
        parent = league.restore(folder / f"round-{step:03}.json.gz")
        decisions = labels[step * batch : (step + 1) * batch]
        if [v["lane"] for v in decisions] != list(range(batch)):
            raise ValueError("Missing decision")
        trials = [decode(v, parent["round"], mode) for v in decisions]
        path = location(root, seed, arm, step)
        header = dict(
            plan=PIN,
            code=digest(Path(__file__)),
            run=fingerprint(tag),
            source=fingerprint(parent),
            ids=[v.identity for v in trials],
        )
        if not path.is_file():
            if not live:
                raise ValueError(f"No commanded launches at {path}")
            if shutil.disk_usage(root).free < reserve * 1e9 + 20e6:
                raise ValueError("Disk reserve would be violated")
            league.store(path, dict(**header, additional=measure(trials, mode, pool)))
        saved = league.restore(path)
        if saved != {**header, "additional": saved["additional"]}:
            raise ValueError("Different source or teacher")
        results = [v.measured(z, mode) for v, z in zip(trials, saved["additional"], strict=True)]
        yield saved, decisions, trials, results


def run(root, units, workers, *, verify, reserve, limit=None):
    if not 1 <= workers <= 16:
        raise ValueError("Use 1 to 16 workers")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for seed, arm in units:
            path = location(root, seed, arm, 0).parent
            total = 0
            with league.lock(path, verify=verify):
                for n, (doc, _, _, _) in enumerate(
                    replay(
                        root, seed, arm, pool=None if verify else pool, reserve=reserve, limit=limit
                    ),
                    1,
                ):
                    total += sum(v is not None for v in doc["additional"]) * 4
                    print(seed, arm, n, total, "additional launches", flush=True)
