"""Make portable training episodes, linking every action to its four complete motions."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cycle_panel as panel
import cycle_trials as tables
import league_motions as sim
import league_moves as source
import league_screen as inputs
import pyarrow as pa
import pyarrow.parquet as pq
import robust_package as package
import robust_results as grading
import robust_turns as rt

from atompile.atlas import referenced
from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint as prompt_id
from nanollm.gears import cycle_game as game
from nanollm.gears import screen
from nanollm.gears.tournament import fingerprint

CARD = panel.BASE / "cards/cycle-play.md"
ARCHIVE = Path("artifacts/experiments/cycle-play")
DEMO = Path("examples/drive/cycle-play.json")
LONG = "league-motions.csv.gz"
MEASUREMENTS = "league-physics.json"
CERT = "cycle-play.json"
TXT, FLOAT, BOOL, INT = package.TXT, package.FLOAT, package.BOOL, package.INT
TRIAL = pa.struct(
    dict(
        condition=TXT,
        token=TXT,
        admissible=BOOL,
        accurate=BOOL,
        delivery=FLOAT,
        failed=pa.list_(TXT),
    )
)
PROPOSAL = pa.struct(
    dict(
        rank=INT,
        code=TXT,
        logp=FLOAT,
        short=pa.struct(dict.fromkeys(screen.COLUMNS, FLOAT)),
        trials=pa.list_(TRIAL),
    )
)
EPISODE = pa.schema(
    dict(
        id=TXT,
        prompt=TXT,
        details=TXT,
        mesh=TXT,
        goal=TXT,
        support_nn=FLOAT,
        proposals=pa.list_(PROPOSAL),
    )
)


def grade(tag, key, row, brief, grid):
    result = rt.regrade(row, key, brief, grid.mesh)
    failed = grading.reasons(result, brief.support)
    return dict(
        condition=tag,
        token=key.token,
        admissible=result["admissible"],
        accurate=result["accurate"],
        delivery=grading.delivery(result),
        failed=failed,
    )


def episode(ex, record, features, links, raw, grids):
    b = record["brief"]
    if (
        ex.id != prompt_id(ex.prompt)
        or ex.task != "drive"
        or ex.split != "train"
        or b != rt.MovingBrief(**json.loads(ex.details))
        or b.mesh not in rt.GEARS["train"]
        or list(features) != record["moves"]
    ):
        raise ValueError("Different self-play input")
    choices = []
    for rank, (code, logp) in enumerate(zip(record["moves"], record["logp"], strict=True), 1):
        trials = [
            grade(name, key, raw[key], b, grids[b.mesh]) for name, key in links[ex.id, code].items()
        ]
        choices.append(dict(rank=rank, code=code, logp=logp, short=features[code], trials=trials))
    row = dict(
        id=ex.id,
        prompt=ex.prompt,
        details=ex.details,
        mesh=b.mesh,
        goal=b.goal,
        support_nn=float(b.support),
        proposals=choices,
    )
    game.ProposalSet.from_row(row)
    game.delivery(row)
    return row


def panel_inputs(folder):
    spec, requests, features, info = inputs.train(folder)
    ref, conditions = source.settings()
    if (
        game.CASES != tables.CASES
        or ref["width"] != game.COUNT
        or any(spec["training"][k] != v for k, v in game.RULE.items())
    ):
        raise ValueError("Different payoff or operating rules")
    jobs, links = sim.schedule(requests, conditions)
    return requests, features, info, jobs, links


def archive_inputs(folder, prior=None):
    requests, x, info, jobs, links = panel_inputs(folder)
    proposals = panel.read(folder / source.SEAL)
    meta = panel.read(prior / "plan.json") if prior else panel.read(folder / MEASUREMENTS)["plan"]
    plan = sim.identify(proposals, jobs, meta["compiled"])
    if plan != meta or prior and prior.name != plan["context"]:
        raise ValueError("Changed schedule")
    grids = sim.virtual()
    if prior:
        raw = {
            k: rt.record(prior, plan["context"], k, b, grids[k.mesh].mesh) for k, b in jobs.items()
        }
        text = tables.csv_text(tables.encode_readings(raw))
        if tables.decode_readings(text, jobs) != raw:
            raise ValueError("Portable motion encoding failed")
        pin = tables.save(folder / LONG, text)
    else:
        pin = panel.read(folder / MEASUREMENTS)["csv"]
        text = tables.read(folder / LONG, pin)
        raw = tables.decode_readings(text, jobs)
        if text != tables.csv_text(tables.encode_readings(raw)):
            raise ValueError("Different motion table")
    receipt = dict(
        plan=plan,
        csv=pin,
        features=fingerprint(info),
        statuses=dict(Counter(r["status"] for r in raw.values())),
        steps=sum(r["steps"] for r in raw.values()),
    )
    if prior:
        panel.source.write_once(folder / MEASUREMENTS, receipt)
    elif receipt != panel.read(folder / MEASUREMENTS):
        raise ValueError("Different physical runs")
    return requests, x, links, raw, grids, receipt


def preview(a):
    req, features, _, jobs, links = panel_inputs(a.reports)
    earlier = panel.read(a.reports / "robust-cycles.json")["plan"]
    if a.preview.name != earlier["context"] or panel.read(a.preview / "plan.json") != earlier:
        raise ValueError("Need the audited teacher motions")
    _, cfg = source.settings()
    machines = Snapshot(a.machines, sha256=cfg["machines"])
    reusable = {k for k in jobs if (a.preview / (k.token + ".json")).is_file()}
    available = [
        i
        for i, r in req.items()
        if all(t in reusable for c in r["moves"] for t in links[i, c].values())
    ]
    if len(available) != 1:
        raise ValueError("Unexpected complete coverage")
    key = available[0]
    ex = next(e for e in examples([source.drive(machines)]) if e.id == key)
    grids = sim.virtual()
    raw = {
        t: rt.record(a.preview, earlier["context"], t, jobs[t], grids[t.mesh].mesh)
        for c in req[key]["moves"]
        for t in links[key, c].values()
    }
    row = episode(ex, req[key], features[key], links, raw, grids)
    data = dict(
        parent=machines.sha256,
        build=earlier["context"],
        episode=row,
        motions=list(tables.encode_readings(raw)),
    )
    panel.source.write_once(a.demo, data)
    print("Shared example", key, row["mesh"], len(raw), fingerprint(data))


def summary(rows):
    def describe(options):
        tests = [t for x in options for t in x["trials"]]
        return dict(
            placements=len(options),
            attempts=len(tests),
            passed=sum(t["admissible"] for t in tests),
            all_passed=sum(all(t["admissible"] for t in x["trials"]) for x in options),
            failures=dict(Counter(f for t in tests for f in t["failed"])),
            delivery=math.fsum(t["delivery"] for t in tests) / len(tests) if tests else None,
        )

    def coverage(group):
        y = [r["proposals"] for r in group]
        choices = [x for options in y for x in options]
        return dict(
            requests=len(group),
            available=sum(
                any(all(t["admissible"] for t in x["trials"]) for x in opts) for opts in y
            ),
            any_delivery=sum(
                any(t["delivery"] > 0 for x in opts for t in x["trials"]) for opts in y
            ),
            first=describe([opts[0] for opts in y]),
            all=describe(choices),
            short_pass=describe([x for x in choices if x["short"]["all_passed"] == 1]),
            short_fail=describe([x for x in choices if x["short"]["all_passed"] != 1]),
        )

    return dict(
        overall=coverage(rows),
        gear={m: coverage([r for r in rows if r["mesh"] == m]) for m in rt.GEARS["train"]},
    )


def publish(dest, machines, rows, raw, receipt, metadata):
    dest = dest.resolve()
    if dest.exists() or not rows or not raw:
        raise ValueError("Need a fresh output folder and complete episodes")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp)
        release = Package(scratch / "dataset", link_large=False)
        ep = scratch / "episodes.parquet"
        table = pa.Table.from_pylist(rows, schema=EPISODE)
        pq.write_table(table, ep, compression="zstd", compression_level=6, row_group_size=256)
        if not pq.read_table(ep, use_threads=False).equals(table):
            raise ValueError("Episode failed to round trip")
        release.table("episodes", "train", ep, rows=len(rows))
        mp = scratch / "motions.parquet"
        package.write(mp, "motions", list(tables.encode_readings(raw)))
        release.table("motions", "train", mp, rows=len(raw))
        for name in ("catalog.json", "objects.csv", "Diamond_Machine_Parts.LICENSE"):
            path = "provenance/" + name
            release.add(
                referenced(machines.root, machines.files, path),
                path,
                sha256=machines.files[path]["sha256"],
            )
        for name, record in metadata.items():
            path = scratch / (name + ".json")
            atomic_json(path, record)
            release.add(path, "provenance/" + path.name)
        release.finish(
            CARD,
            "AtomPile Cycle Play",
            "episodes",
            dict(MACHINES=machines.sha256, BUILD=receipt["plan"]["context"]),
        )
        if dest.is_symlink() or dest.exists():
            raise FileExistsError(dest)
        release.path.rename(dest)
    return dict(
        sha256=digest(dest / "manifest.json"),
        files=sum(f.is_file() for f in dest.rglob("*")),
        bytes=sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()),
    )


def build(a):
    req, x, links, raw, grids, receipt = archive_inputs(a.reports, a.raw)
    _, cfg = source.settings()
    machines = Snapshot(a.machines, sha256=cfg["machines"])
    rows = []
    for ex, k in zip(examples([source.drive(machines)]), req, strict=True):
        if ex.id != k:
            raise ValueError("Different episode order")
        rows.append(episode(ex, req[k], x[k], links, raw, grids))
    demo = panel.read(a.demo)
    if [r for r in rows if r["id"] == demo["episode"]["id"]] != [demo["episode"]] or len(
        raw
    ) != len({t["token"] for r in rows for p in r["proposals"] for t in p["trials"]}):
        raise ValueError("Changed shared example or incomplete coverage")
    stats = summary(rows)
    metadata = dict(
        physics=receipt,
        summary=stats,
        proposals=panel.read(a.reports / source.SEAL),
        conditions=cfg,
        rule=game.RULE,
        short=dict(columns=list(screen.COLUMNS), **panel.read(a.reports / inputs.TRAIN_SEAL)),
    )
    record = publish(a.out, machines, rows, raw, receipt, metadata)
    record.update(parent=machines.sha256, summary=stats, measurements=fingerprint(receipt))
    panel.source.write_once(a.receipt or a.reports / CERT, record)
    print(record["sha256"], record["bytes"], stats["overall"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--demo", type=Path, default=DEMO)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--out", type=Path, default=ARCHIVE)
    p.add_argument("--receipt", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--raw", type=Path)
    group.add_argument("--preview", type=Path)
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(d.resolve()) for d in (a.reports, a.machines)):
        p.error("Separate output from source")
    pa.set_cpu_count(1)
    if a.preview:
        preview(a)
    else:
        build(a)
