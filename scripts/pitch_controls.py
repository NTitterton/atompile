"""Recover observed motor decisions using two small tables and compare sensors at fixed history."""

import argparse
import json
import math
from pathlib import Path

from atompile import pitch
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot

PARENT = Path("reports/bevel-pitch.json")
REPORT = Path("reports/bevel-pitch-controls.json")
FOLDER = Path("artifacts/experiments/bevel-pitch")


def bounds(x, limit):
    return -1 if x <= 1.0e-10 else 1 if x >= limit - 1.0e-10 else 0


def describe(t):
    # Compare two commands at the same state. The alternate one has no observed outcome.
    scores = []
    switches = opposite = 0
    by_sensor = {}
    for sensor in ("instant", "average"):
        commands = [t.command(obs.reading, sensor=sensor) for obs in t.decisions]
        by_sensor[sensor] = [bounds(x, t.limit) for x in commands]
        scores.append(commands)
    for a, b in zip(*by_sensor.values(), strict=True):
        switches += a != b
        opposite += a * b == -1
    n = len(t.decisions)
    return dict(
        decisions=n,
        clipped=sum(abs(v) for v in by_sensor[t.method]),
        instantaneous_bounds=sum(abs(v) for v in by_sensor["instant"]),
        average_bounds=sum(abs(v) for v in by_sensor["average"]),
        different_regions=switches,
        opposite=opposite,
        average_command_change=math.fsum(abs(x - y) for x, y in zip(*scores, strict=True)) / n,
        output_mae=math.fsum(abs(z.outcome.output - 1.0) for z in t.decisions) / n,
        signed_progress=math.fsum(z.outcome.output for z in t.decisions) / n,
        reversed_intervals=sum(z.outcome.output < 0.0 for z in t.decisions),
    )


def audit(db):
    parent = json.loads(PARENT.read_bytes())
    all_drives = {t.name: t for t in pitch.trajectories(db)}
    expected = {
        f"p59-{step}-{sign}-{method}"
        for step in ("coarse", "refined")
        for sign in ("forward", "reverse")
        for method in ("instant", "average")
    }
    if set(all_drives) != expected or set(parent["results"]) != expected:
        raise ValueError("Incomplete drive comparison")
    data = {}
    pairs = {}
    for name, t in all_drives.items():
        stat = describe(t)
        if (
            t.load_pn_nm != (810.0 if "-forward-" in name else -810.0)
            or t.step_fs != (0.2 if "-coarse-" in name else 0.1)
            or name.split("-")[-1] != t.method
        ):
            raise ValueError("Motor history attached to the wrong condition")
        measured = parent["results"][name]["full"]
        if (
            stat["output_mae"] != measured["mae"]["output"]
            or stat["clipped"] != measured["clipped"]
            or stat["signed_progress"] != measured["signed_progress"]["output"]
        ):
            raise ValueError("Inconsistent run statistics")
        data[name] = stat
    for step in ("coarse", "refined"):
        deltas = {}
        for sign in ("forward", "reverse"):
            prefix = f"p59-{step}-{sign}-"
            a, b = (all_drives[prefix + method] for method in ("average", "instant"))
            first_a, first_b = a.decisions[0], b.decisions[0]
            if first_a != first_b or a.decisions[1].reading != b.decisions[1].reading:
                raise ValueError("Initial motion does not match")
            deltas[sign] = data[a.name]["output_mae"] - data[b.name]["output_mae"]
        delta = 0.5 * (deltas["forward"] + deltas["reverse"])
        if delta != parent["comparison"][step]["output_mae"]:
            raise ValueError("Different signed comparison")
        pairs[step] = dict(**deltas, mean=delta)
    return dict(
        dataset=db.sha256,
        parent=digest(PARENT),
        reader=digest(Path(pitch.__file__)),
        script=digest(Path(__file__)),
        runs=data,
        pairs=pairs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--sha256", required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = audit(Snapshot(a.folder, sha256=a.sha256))
    if a.verify or REPORT.exists():
        if doc != json.loads(REPORT.read_bytes()):
            raise ValueError("Changed readings, controller or output measurements")
    else:
        atomic_json(REPORT, doc)
    print(REPORT, digest(REPORT), doc["pairs"])


if __name__ == "__main__":
    main()
