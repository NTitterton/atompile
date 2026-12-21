"""Secondary torque analysis using the existing eight-neighbor rule and training data only."""

import argparse
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.library import analysis, arena, lookup, motor_score, physical, powered
from nanollm.library.neighbors import Nearest
from nanollm.synthesis import teachers

FORECAST = Path("reports/motor-fit/neighbors.json")
REPORT = Path("reports/motor-neighbors.json")
CONFIG = Path("configs/library-neighbors.json")
read = physical.read


def settings():
    plan = read(powered.PLAN)
    cfg, prior = read(physical.PLAN), read(physical.PREVIOUS)
    return plan, cfg, prior, physical.operating_tests(cfg, prior)


def tables(model):
    """Read only the 1,152 saved supervision windows before the powered export exists."""
    folder = powered.ROOT / "supervision"
    source = folder / "protocol.json"
    meta = read(source)
    plan, cfg, prior, _ = settings()
    if (
        meta["role"] != "supervision"
        or meta["plan"] != plan
        or meta["cfg"] != cfg
        or meta["prior"] != prior
        or meta["library"] != model.archive
    ):
        raise ValueError("Mismatched training plan or program menu")
    windows = powered.windows("supervision", plan, cfg, prior)
    data = powered.Panel(folder, meta, digest(source), windows)
    values = {}
    for block in data.blocks():
        for req, utilities in motor_score.targets(block, "supervision", prior):
            key = fingerprint(req.record())
            if key in values:
                raise ValueError("Duplicate training request")
            values[key] = utilities
    return values


def forecast(model, values):
    """Change only the labels. Both controls use the same eight requests, distances and ties."""
    plan, _, _, requests = settings()
    if len(values) != 6912 or set(values) != set(model.model.values):
        raise ValueError("Different supervision requests")
    controls = []
    for req in requests:
        response = model.rank(req)
        ids = response["neighbor_ids"]
        if len(ids) != 8 or len(set(ids)) != 8:
            raise ValueError("Expected eight different training neighbors")
        scores = [math.fsum(values[k][j] for k in ids) / 8 for j in range(arena.N)]
        controls.append(
            dict(
                request_id=fingerprint(req.record()),
                neighbors=ids,
                speed_lookup=response["ranked"][0]["library_index"],
                motor_lookup=max(range(arena.N), key=scores.__getitem__),
            )
        )
    return dict(
        version="motor-neighbor-control-v1",
        analysis="Secondary comparison added during test integration, before reading the outcomes",
        control=digest(CONFIG),
        lookup=lookup.SHA256,
        supervision=fingerprint({k: list(v) for k, v in sorted(values.items())}),
        metric="Mean capped load work with zero on failure over the four original challenges",
        bootstrap=plan["bootstrap"],
        contrast="Selected motor adapter minus motor lookup, familiar orders then reversal",
        actions=controls,
    )


def metrics(group, cases):
    if set(group) != set(cases):
        raise ValueError("Each deployment needs the four original challenges")
    data = [group[c] for c in cases]
    for row in data:
        if not 0 <= row["credit"] <= 1 or not row["admissible"] and row["credit"]:
            raise ValueError("Bad failure credit")
    passed = sum(r["admissible"] for r in data)
    return {
        "credit": math.fsum(r["credit"] for r in data) / len(data),
        "passed": passed / len(data),
        "all_pass": float(passed == len(data)),
        "delivery": math.fsum(r["delivery_fraction"] for r in data if r["admissible"]) / len(data),
    }


def compare(root, sha, sealed):
    """Replay both nearest-neighbor predictions before consulting any motion outcomes."""
    plan, cfg, prior, requests = settings()
    train = arena.Arena.open(root, "train", sha=sha, powered=True)
    neighbor = Nearest(train, read(CONFIG))
    model = lookup.Lookup()
    if forecast(model, neighbor.values) != sealed:
        raise ValueError("Changed training set or eight-neighbor forecasts")
    context, scores = arena.game_files(root, "test", sha, powered=True)
    obs = [arena.Observation.read(r) for r in pq.read_table(context[0]).to_pylist()]
    for x, q, action in zip(obs, requests, sealed["actions"], strict=True):
        if (
            x.request_id != fingerprint(q.record())
            or x.request_id != action["request_id"]
            or list(neighbor.neighbors(x)) != action["neighbors"]
            or neighbor(x) != action["motor_lookup"]
            or model.model(x) != action["speed_lookup"]
        ):
            raise ValueError("Different neighbor sets or decisions")

    selected = {}
    for row in pq.read_table(scores[0]).to_pylist():
        if "powered" in row["chosen_by"]:
            key = row["request_id"]
            if key in selected or not row["in_library"]:
                raise ValueError("Changed recommended policy")
            selected[key] = row["candidate"]
    if set(selected) != {o.request_id for o in obs}:
        raise ValueError("Incomplete adapter forecasts")

    manifest = read(root / "manifest.json")
    name = "powered_motion-test.parquet"
    key = name if name in manifest["files"] else f"data/powered_motion/test/{name}"
    motion_sha = manifest["files"][key]["sha256"]
    if digest(root / key) != motion_sha:
        raise ValueError("Changed test motion")
    groups = {}
    fields = [
        "request_id",
        "candidate",
        "challenge",
        "refined",
        "ordinal",
        "codes",
        "admissible",
        "credit",
        "delivery_fraction",
    ]
    for row in pq.read_table(root / key, columns=fields).to_pylist():
        if row["refined"]:
            continue
        i, j, c = row["ordinal"], row["candidate"], row["challenge"]
        group = groups.setdefault((i, j), {})
        if (
            not 0 <= i < len(obs)
            or not 0 <= j < arena.N
            or row["request_id"] != obs[i].request_id
            or tuple(row["codes"]) != obs[i].programs[j]
            or c in group
        ):
            raise ValueError("Changed or repeated trial")
        group[c] = row
    if len(groups) != arena.N * len(obs):
        raise ValueError("Missing measurements")
    results = {k: metrics(g, plan["test"]["cases"]) for k, g in groups.items()}
    decisions = {
        "adapter": [selected[o.request_id] for o in obs],
        **{
            label: [a[label] for a in sealed["actions"]]
            for label in ("motor_lookup", "speed_lookup")
        },
    }
    summary = {}
    for key, pairs in (
        ("familiar", prior["training_pairs"]),
        ("reversed", prior["transfer_pairs"]),
    ):
        ids = [i for i, o in enumerate(obs) if o.pair in pairs]
        sample = analysis.samples(
            dict(cfg, bootstrap=plan["bootstrap"]), [requests[i] for i in ids]
        )
        outcome = {
            method: {
                metric: np.array([results[i, choices[i]][metric] for i in ids])
                for metric in ("credit", "passed", "all_pass", "delivery")
            }
            for method, choices in decisions.items()
        }
        means = {
            method: dict(
                credit=float(row["credit"].mean()),
                delivery=float(row["delivery"].mean()),
                passes=int(4 * row["passed"].sum()),
                panels=int(row["all_pass"].sum()),
            )
            for method, row in outcome.items()
        }
        intervals = {
            f"adapter_vs_{control}": {
                metric: analysis.contrast(
                    values, outcome[control][metric], sample, plan["bootstrap"]["interval"]
                )
                for metric, values in outcome["adapter"].items()
            }
            for control in ("motor_lookup", "speed_lookup")
        }
        summary[key] = dict(requests=len(ids), results=means, paired=intervals)
    return dict(
        version=sealed["version"],
        forecast=fingerprint(sealed),
        motion=motion_sha,
        results=summary,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["forecast", "report", "check"])
    p.add_argument("root", type=Path, nargs="?", default=Path("artifacts/atompile/powered"))
    p.add_argument("--sha256")
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    if args.stage == "forecast":
        control = lookup.Lookup()
        teachers.persist(FORECAST, forecast(control, tables(control)))
        print("Secondary forecasts", digest(FORECAST))
    else:
        if args.stage == "check" and not args.report.is_file():
            raise FileNotFoundError(args.report)
        result = compare(
            args.root, args.sha256 or digest(args.root / "manifest.json"), read(FORECAST)
        )
        teachers.persist(args.report, result)
        for name, group in result["results"].items():
            print(name, group["results"], group["paired"]["adapter_vs_motor_lookup"]["credit"])
