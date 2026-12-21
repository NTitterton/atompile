"""Measure how reproducible the cycle teachers are across two builds and two time steps."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cycle_labels as labels
import robust_results as grade

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reports/robust-cycles.json"
STUDY = ROOT / "reports/cycle-study.json"
RUNS = Path("runs/robust-turns")
FILE = "robust-platform.csv.gz"
RECEIPT = "robust-platform.json"
TARGETS = grade.ARMS
CASES = ("nominal", "near", "far", "reverse")
ORDER = ("spark_5", "spark_2.5", "mac_5", "mac_2.5")
KEYS = (
    "build",
    "id",
    "mesh",
    "teacher",
    "code",
    "condition",
    "token",
    "status",
    "admissible",
    "delivery",
)


def entries(panel, host, phase):
    build = host + ("_5" if phase == "primary" else "_2.5")
    for i, r in sorted(panel.rows.items()):
        for arm, case in itertools.product(TARGETS, CASES):
            t = r["trials"][arm, phase, case]
            yield dict(
                build=build,
                id=i,
                mesh=r["brief"].mesh,
                teacher=arm,
                code=r["actions"][arm],
                condition=case,
                token=t["token"],
                status=t["status"],
                admissible=int(t["admissible"]),
                delivery=grade.delivery(t),
            )


def data(source):
    b = io.StringIO(newline="")
    w = csv.DictWriter(b, fieldnames=KEYS, lineterminator="\n")
    w.writeheader()
    w.writerows(source)
    return b.getvalue().encode("ascii")


def read(buffer, versions):
    reader = csv.DictReader(io.StringIO(buffer.decode("ascii"), newline=""))
    if tuple(reader.fieldnames or ()) != KEYS:
        raise ValueError("Changed comparison schema")
    moves, meshes = {}, {}
    table = {v: {} for v in versions}
    for r in reader:
        key = (r["id"], r["teacher"], r["condition"])
        build = r["build"]
        passed = r["admissible"] == "1"
        value = float(r["delivery"])
        if (
            build not in table
            or key in table[build]
            or key[1] not in TARGETS
            or key[2] not in CASES
            or r["admissible"] not in ("0", "1")
            or not (0 <= value <= 1.011)
            or (not passed and value != 0)
            or (passed and r["status"] != "completed")
            or moves.setdefault(key[:2], r["code"]) != r["code"]
            or meshes.setdefault(key[0], r["mesh"]) != r["mesh"]
        ):
            raise ValueError("Inconsistent grade, request or proposal")
        table[build][key] = dict(r, admissible=passed, delivery=value, phase="primary")
    expected = set(itertools.product(meshes, TARGETS, CASES))
    if not meshes or any(block.keys() != expected for block in table.values()):
        raise ValueError("Missing measurements in a comparison")
    return table, meshes


def explain(source, dest):
    """Cross-grade the choices made on one build against another. All bids precede test use."""
    if source.keys() != dest.keys() or not source:
        raise ValueError("Missing label comparison")
    flips = 0
    loss = []
    margins = []
    for i, r in source.items():
        other = dest[i]
        if any(r[k] != other[k] for k in TARGETS):
            raise ValueError("The placement codes have changed")
        different = r["cycle_target"] != other["cycle_target"]
        flips += different
        loss.append(abs(other["difference"]) if different else 0.0)
        if different:
            margins.append(abs(r["difference"]))
    regret = math.fsum(loss) / len(loss)
    best = math.fsum(x["cycle_delivery"] for x in dest.values()) / len(loss)
    return dict(
        requests=len(loss),
        changed=flips,
        from_strict_difference=sum(x > 0 for x in margins),
        margin_under_one_point=sum(x < 0.01 for x in margins),
        mean_loss=regret,
        largest_loss=max(loss),
        transferred_delivery=best - regret,
        own_delivery=best,
    )


def compare(table, meshes):
    winners = {}
    report = {}
    for label, block in table.items():
        decisions = list(labels.decisions(block.values(), CASES))
        winners[label] = {r["id"]: r for r in decisions}
        group = {}
        for arm in TARGETS:
            seq = [t for k, t in block.items() if k[1] == arm]
            group[arm] = dict(
                grades=len(seq),
                passed=sum(r["admissible"] for r in seq),
                mean=grade.average([r["delivery"] for r in seq]),
                all_four=sum(all(block[i, arm, c]["admissible"] for c in CASES) for i in meshes),
            )
        report[label] = dict(
            **group,
            targets=fingerprint(decisions),
            changed=sum(r["cycle_target"] != r[TARGETS[0]] for r in decisions),
            ties=sum(r["difference"] == 0 for r in decisions),
            ideal_delivery=grade.average([r["cycle_delivery"] for r in decisions]),
        )
    builds = list(table)
    patterns = Counter()
    by_mesh = defaultdict(Counter)
    for i, mesh in meshes.items():
        mask = "".join(
            "N" if winners[k][i]["cycle_target"] != winners[k][i][TARGETS[0]] else "S"
            for k in builds
        )
        patterns[mask] += 1
        by_mesh[mesh][mask] += 1
    transfers = {a: {b: explain(winners[a], winners[b]) for b in builds if b != a} for a in builds}
    return dict(
        builds=builds,
        measurements=report,
        patterns=dict(sorted(patterns.items())),
        by_mesh={m: dict(sorted(c.items())) for m, c in sorted(by_mesh.items())},
        unanimous=sum(n for p, n in patterns.items() if len(set(p)) == 1),
        transfer=transfers,
    )


def audit(payload, panels, versions):
    table, meshes = read(payload, versions)
    stats = compare(table, meshes)
    if (
        stats["measurements"]["spark_5"]["targets"]
        != json.loads(STUDY.read_bytes())["cfg"]["targets"]
        or len(meshes) != panels["spark"]["plan"]["requests"]
    ):
        raise ValueError("Supervised targets or counts changed")
    for key in versions:
        host, dt = key.split("_")
        phase = "primary" if dt == "5" else "refined"
        r = panels[host][phase]["all"]
        for name, arm in zip(("robust", "nominal"), TARGETS, strict=True):
            actual = stats["measurements"][key][arm]
            old = r["overall"][name]
            if (
                actual["passed"] != old["passed"]
                or actual["grades"] != old["attempts"]
                or actual["all_four"] != r["pass_every"][name]
                or abs(actual["mean"] - old["unconditional_delivery"]) > 1e-14
            ):
                raise ValueError("Incorrect retained outcomes")
        if host == "mac":
            left = table["spark_" + dt]
            for arm in TARGETS:
                selected = [(t, table[key][k]) for k, t in left.items() if k[1] == arm]
                if any(x["token"] != y["token"] for x, y in selected):
                    raise ValueError("Unmatched host settings")
                meta = panels["platform"][phase]["grades"][arm]["overall"]
                if (
                    sum(x["admissible"] != y["admissible"] for x, y in selected) != meta["changed"]
                    or sum(x["status"] != y["status"] for x, y in selected)
                    != meta["different_state"]
                ):
                    raise ValueError("Invalid host sensitivity count")
    return stats


def replay_equal(a, b, field=None):
    """Only the builtin sum of delivered fractions changed between Python 3.11 and 3.12."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(replay_equal(a[k], b[k], k) for k in a)
    if field == "unconditional_delivery" and isinstance(a, float):
        return abs(a - b) <= 1e-14
    return a == b


def generate(args):
    base = json.loads(REFERENCE.read_bytes())
    cfg = json.loads(grade.rt.CFG.read_bytes())
    if tuple(cfg["cases"]) != CASES or cfg["dt_ps"] != [0.005, 0.0025]:
        raise ValueError("Changes to teacher settings")
    source = Snapshot(args.labels, sha256=cfg["source"])
    inputs = grade.rt.study(args.machines, args.labels, cfg)
    refs = grade.calibration(source, inputs[1])
    phases = grade.PHASES[:2] if args.primary_only else grade.PHASES
    spark = grade.collect(args.spark, cfg, inputs, refs, phases=phases)
    mac = grade.collect(args.mac, cfg, inputs, refs, phases=phases)
    primary = grade.summary(spark, phases)
    keys = ["plan", "strict", "identical", "calibration", *phases[1:]]
    if not args.primary_only:
        keys.extend(["physical", "time_step"])
    diff = [k for k in keys if not replay_equal(primary[k], base[k])]
    if diff or mac.plan["compiled"]["os"] != "Darwin" or spark.plan["compiled"]["os"] != "Linux":
        raise ValueError(f"Unrecognized reference or replay build {diff}")
    checks = {phase: grade.sensitivity(spark, mac, phase, phase) for phase in phases[1:]}
    replica = grade.summary(mac, phases)
    panels = {"spark": primary, "mac": replica, "platform": checks}
    versions = ORDER[::2] if args.primary_only else ORDER
    payload = data(
        itertools.chain.from_iterable(
            entries(panel, host, p)
            for panel, host in [(spark, "spark"), (mac, "mac")]
            for p in phases[1:]
        )
    )
    stats = audit(payload, panels, versions)
    if args.primary_only:
        print(stats["transfer"]["spark_5"]["mac_5"])
        return
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    with (
        (out / FILE).open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mtime=0, mode="wb") as f,
    ):
        f.write(payload)
    atomic_json(
        out / RECEIPT,
        dict(
            version="drive-builds-v1",
            source=digest(REFERENCE),
            study=digest(STUDY),
            csv_sha256=hashlib.sha256(payload).hexdigest(),
            repetition=replica,
            platform=checks,
            teachers=stats,
        ),
    )
    print(stats["unanimous"], "unchanged", stats["transfer"]["spark_5"]["mac_2.5"])


def verify(out):
    record = json.loads((out / RECEIPT).read_bytes())
    old = json.loads(REFERENCE.read_bytes())
    payload = gzip.decompress((out / FILE).read_bytes())
    if (
        record["source"] != digest(REFERENCE)
        or record["study"] != digest(STUDY)
        or hashlib.sha256(payload).hexdigest() != record["csv_sha256"]
        or record["teachers"]
        != audit(
            payload, dict(spark=old, mac=record["repetition"], platform=record["platform"]), ORDER
        )
    ):
        raise ValueError("Platform report changed")
    return record["teachers"]


DECISIONS = "robust-decisions.csv"


def choices(out):
    """Provide all four decisions and margins per request on measured training records."""
    payload = gzip.decompress((out / FILE).read_bytes())
    table, meshes = read(payload, ORDER)
    winners = {
        build: {r["id"]: r for r in labels.decisions(block.values(), CASES)}
        for build, block in table.items()
    }
    items = []
    for i, mesh in sorted(meshes.items()):
        rows = [winners[build][i] for build in ORDER]
        codes = [r["cycle_target"] for r in rows]
        labels_same = len(set(codes)) == 1
        loss = max(
            abs(r["difference"]) if code != codes[0] else 0.0
            for r, code in zip(rows, codes, strict=True)
        )
        items.append(
            dict(
                id=i,
                mesh=mesh,
                stable=int(labels_same),
                **{k: rows[0][k] for k in TARGETS},
                **dict(zip(ORDER, codes, strict=True)),
                **{f"margin_{b}": r["difference"] for b, r in zip(ORDER, rows, strict=True)},
                worst_transfer_loss=loss,
            )
        )
    s = io.StringIO(newline="")
    w = csv.DictWriter(s, fieldnames=list(items[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return s.getvalue().encode("ascii")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--spark",
        type=Path,
        default=RUNS / "8a82ef68f8ccfd4aa2ad451415e7b0ec9be00455c4d99b419414c88c11981be2",
    )
    p.add_argument(
        "--mac",
        type=Path,
        default=RUNS / "12742c529c6fb214e1e1b2207cc079cc068433080661566dc94bbe21fc213d5e",
    )
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--labels", type=Path, default=Path("artifacts/experiments/robust"))
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--primary-only", action="store_true")
    p.add_argument(
        "--decisions", action="store_true", help="Write one row per request to robust-decisions.csv"
    )
    args = p.parse_args()
    if any(
        args.out.resolve().is_relative_to(d.resolve())
        for d in (args.spark, args.mac, args.machines, args.labels)
    ):
        p.error("Use a separate output location")
    if args.decisions and args.primary_only:
        p.error("Decisions require all builds and time steps")
    if args.verify:
        print(verify(args.out)["unanimous"])
    else:
        generate(args)
    if args.decisions:
        (args.out / DECISIONS).write_bytes(choices(args.out))
