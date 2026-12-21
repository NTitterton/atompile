"""Read the placement CSV, reconstruct the sealed designs and independently grade every trial."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from dataclasses import fields
from pathlib import Path

import placement_panel as panel

from atompile.fetch import digest
from nanollm.gears import transfer
from nanollm.gears.mount_report import verify_trial
from nanollm.gears.surface import AXIAL, CLOCKS, LOW
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import MovingBrief

STUDY = Path("reports/placement-study.json")
REPORT = Path("reports/placement-panel.json")
EARLIER = Path("examples/drive/policies.json")
TABLE = Path("reports/placement-trials.csv")
CAD = "43426c26b3f87e520ab5b12c9e9355ee18a4cb226bc3846c5f70a346bac86327"
BRIEF = sorted(field.name for field in fields(MovingBrief))
SHORT = ("short_utility", "short_nominal_pass", "short_all_pass")
TEXT = {"mesh", "goal", "trial", "status", "reason"}


def load(p):
    return json.loads(p.read_bytes())


def decode(k, v):
    return v if k in TEXT else json.loads(v)


def encode(v):
    return v if isinstance(v, str) else json.dumps(v, allow_nan=False)


def pack(plan, data):
    """Encode all rows, preserving the distinction between a null reading and an absent field."""
    rows = []
    for (i, action), cases in sorted(data.items()):
        req = plan["requests"][i]
        choices = {k: v for k, v in req["selected"].items() if v["move"] == action}
        if len({fingerprint(v) for v in choices.values()}) != 1:
            raise ValueError("Different short grades for one mounting")
        choice = next(iter(choices.values()))
        for case, motion in cases.items():
            rows.append(
                dict(
                    id=req["id"],
                    action=action,
                    case=case,
                    policies=" ".join(choices),
                    **{"request_" + k: v for k, v in req["brief"].items()},
                    **{k: choice[k] for k in SHORT},
                    **motion,
                )
            )
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({k: encode(v) for k, v in row.items()})
    return buf.getvalue()


def unpack(content, report):
    requests = report["panel"]
    ids = {r["id"]: i for i, r in enumerate(requests)}
    if len(ids) != len(requests):
        raise ValueError("Duplicate request")
    data, briefs, choices = {}, {}, {}
    for row in csv.DictReader(io.StringIO(content)):
        i = ids[row.pop("id")]
        action, case, names = (row.pop(k) for k in ("action", "case", "policies"))
        brief = {k: decode(k, row.pop("request_" + k)) for k in BRIEF}
        short = dict(move=action, calls=1, **{k: decode(k, row.pop(k)) for k in SHORT})
        choice = (i, action)
        if brief != briefs.setdefault(i, brief) or short != choices.setdefault(choice, short):
            raise ValueError("Inconsistent request or short grade")
        policies = [k for k, a in requests[i]["moves"].items() if a == action]
        cases = data.setdefault(choice, {})
        if not policies or names.split() != policies or case in cases:
            raise ValueError("Unassigned or duplicate trial")
        cases[case] = {k: decode(k, v) for k, v in row.items() if v != ""}
    rebuilt = [
        dict(
            id=r["id"],
            slot=r["slot"],
            brief=briefs[i],
            selected={k: choices[i, action] for k, action in r["moves"].items()},
        )
        for i, r in enumerate(requests)
    ]
    return rebuilt, data


def verify_measurements(requests, data, cfg):
    for (i, code), cases in data.items():
        req = requests[i]
        brief = MovingBrief(**req["brief"])
        a, b = [int(s[1:]) for s in brief.mesh.split("-")]
        x, y, z = brief.point(code)
        # Each of the three reserved meshes uses a quarter-angstrom spacing grid.
        if brief.mesh not in transfer.bank.GEARS["test"]:
            raise ValueError("Wrong split")
        mount = [0, 0, round(LOW[brief.mesh] + 0.25 * x, 4), AXIAL[y], CLOCKS[z]]
        trials = list(transfer.conditions(cfg, brief, req["slot"]))
        if set(cases) != {name for name, _, _ in trials}:
            raise ValueError("Incomplete conditions")
        for name, case, dt in trials:
            mode = dict(pitches=math.lcm(a, b), dt=dt)
            row = cases[name]
            if row.get("mesh", brief.mesh) != brief.mesh:
                raise ValueError("Mismatched gear pair")
            verify_trial(row, mount, case, mode, req["brief"], follower_teeth=b)


def compare(saved, actual, field=""):
    if type(saved) is not type(actual):
        raise ValueError("Different type at " + field)
    if isinstance(saved, dict) and saved.keys() == actual.keys():
        for k in saved:
            compare(saved[k], actual[k], k)
    elif isinstance(saved, list) and len(saved) == len(actual):
        for a, b in zip(saved, actual, strict=True):
            compare(a, b, field)
    elif saved != actual:
        if field == "unconditional_delivery" and abs(saved - actual) < 2e-15:
            return
        raise ValueError("Changed result at " + field)


def check(content):
    d, study = load(REPORT), load(STUDY)
    requests, data = unpack(content, d)
    cfg = d["config"]
    old = set(load(EARLIER)["proposals"])
    if (
        len(old) != 72
        or fingerprint(sorted(old)) != d["excluded"]
        or any(r["id"] in old for r in requests)
        or d["selection"] != study["selection"]
        or d["inputs"] != digest(STUDY)
        or fingerprint([[i, c, r] for (i, c), r in sorted(data.items())]) != d["trials"]
    ):
        raise ValueError("Changed inputs, overlap or measurements")
    plan = dict(
        config=cfg,
        requests=requests,
        models=d["models"],
        selection=d["selection"],
        old_ids=d["excluded"],
        decisions=study["decisions"],
        v1=study["cfg"]["full_cycles"]["v1"],
        cad=CAD,
        code=transfer.source_hashes(),
        source=digest(Path(panel.__file__)),
        study=fingerprint(study["cfg"]),
        transfer=fingerprint(load(panel.TRIAL)),
    )
    raw = (json.dumps(plan, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    if hashlib.sha256(raw).hexdigest() != d["recipe"]:
        raise ValueError("Changed proposal lock")
    verify_measurements(requests, data, cfg)
    stats = panel.summarize(plan, data, {i: d["build"] for i in range(len(requests))})
    compare({k: d[k] for k in stats}, stats)
    if pack(plan, data) != content:
        raise ValueError("Non-canonical CSV")
    return stats


def export(root):
    plan = load(root / "recipe.json")
    runs = {}
    stamp = digest(root / "recipe.json")
    build = load(REPORT)["build"]
    for i, r in enumerate(plan["requests"]):
        for k in {v["move"] for v in r["selected"].values()}:
            item = load(root / "runs" / f"{i:03d}-{k}.json")
            if (item["id"], item["action"], item["build"], item["recipe"]) != (
                r["id"],
                k,
                build,
                stamp,
            ):
                raise ValueError("Different trial identity")
            runs[i, k] = item["cases"]
    return pack(plan, runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, help="Build a fresh table from the run directory")
    p.add_argument("--csv", type=Path, default=TABLE)
    a = p.parse_args()
    content = export(a.run) if a.run else a.csv.read_text()
    stats = check(content)
    if a.run:
        with a.csv.open("x", newline="") as f:
            f.write(content)
    print(
        "Verified",
        stats["requests"],
        "requests,",
        stats["simulations"],
        "simulations,",
        stats["steps"],
        "steps",
    )
