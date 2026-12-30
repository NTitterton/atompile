"""Apply the same free-rim fixture to each locked Open Exchange finalist."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import digest
from nanollm.workshop import exchange_jobs as springs
from nanollm.workshop import flexible_exchange as study

if __package__:
    from . import check_rim_release as release
else:
    import check_rim_release as release

sim, p = release.sim, release.p
lab, rig = sim.lab, p.rig
api = study.api
encode = sim.encode
LIMIT = 12_000_000
MODES = ("measure", "repeat")


def tools():
    return {
        k.__name__.split(".")[-1]: digest(Path(k.__file__))
        for k in (
            sim,
            lab,
            release,
            sim.audit,
            p,
            p.original,
            p.model,
            p.scale,
            p.free_states,
            rig,
            springs,
            springs.f,
        )
    }


def conditions(pin):
    cfg = study.settings()
    limits = lab.settings(cfg["sources"][str(lab.panel.SPEC)])["limits"]
    sim.fixed()
    plan = study.read(study.PLAN, pin)
    if plan["rules"] != study.PIN or plan["source"] != study.source():
        raise ValueError("Changed selection")
    return dict(
        plan=pin,
        protocol=study.PIN,
        solver=p.evidence(),
        runner=digest(Path(__file__)),
        sources=tools(),
        limits=limits,
    )


def rotor(job):
    _, parent, row, edit, arcs, fields = job
    part, detail = study.rebuild(parent, row, edit["move"], arcs, fields)
    if detail != edit:
        raise ValueError("Different atoms or bounds")
    return part


def inventory(path):
    if path.is_symlink() or not path.is_dir() or any(q.is_symlink() for q in path.iterdir()):
        raise ValueError("Expected a real trial directory")
    return {q.name for q in path.iterdir()}


def frozen(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Expected a small energy record")
    body = path.read_bytes()
    data = json.loads(body)
    if encode(data) != body:
        raise ValueError("Noncanonical measurements")
    return data


def withdrawals(folder, source, part, zero, rows, library):
    """Start a separate relaxation from each loaded endpoint."""
    engine = rig.Simulator.local()
    initial = p.positions(source, "zero.bin", zero, len(part.atoms.numbers))
    frames = {int(k.split(".")[0]) for k in rows}
    fixtures = {j: p.model.Fixture.build(part, j) for j in frames}
    metric = p.scale.metric(fixtures[min(frames)])
    raw = {}
    for key, point in rows.items():
        sector = int(key.split(".")[0])
        frame = fixtures[sector]
        name = key + ".bin"
        state = p.positions(source, name, point, len(frame.z))
        y = state[frame.order, :3]
        raw[key] = sim.solve(frame, engine, library, metric, y, folder / name)
        print("released", source.parent.name, key, flush=True)
    rig.save(folder / "receipt.json", encode(raw))
    return release.inspect(part, folder, source, zero, initial, rows, raw, engine, library)


def experiment(root, job, header, library):
    part = rotor(job)
    tag, menu, _, edit, arcs, _ = job
    first = root / "loads"
    first.mkdir(mode=0o700)
    info = dict(
        tag=tag,
        id=menu["id"],
        move=edit["move"],
        carbon_sha256=edit["carbon_sha256"],
        pair_mDa=menu["pair_mDa"],
        inputs=header,
    )
    try:
        data = p.measure(library, part, arcs, first)
    except ValueError as exc:
        if str(exc) not in lab.FAILURES:
            raise
        partial = {k: digest(first / k) for k in sorted(inventory(first))}
        info.update(failure=str(exc), partial=partial, measurement=None, releases=None)
        info["audit"] = sim.audit.partial(info, first, arcs)
    else:
        audit = p.audit(library, part, arcs, first, data)
        info.update(failure=None, measurement=data, audit=audit)
        zero, rows = api.returns.access(info, "direct")
        last = root / "returns"
        last.mkdir(mode=0o700)
        info["releases"] = withdrawals(last, first, part, zero, rows, library)
    rig.save(root / "entry.json", encode(info))
    return info


def inspect(root, job, header, library, *, again):
    tag, menu, _, edit, arcs, _ = job
    info = frozen(root / "entry.json")
    if (
        info["tag"] != tag
        or info["move"] != edit["move"]
        or info["id"] != menu["id"]
        or info["carbon_sha256"] != edit["carbon_sha256"]
        or info["pair_mDa"] != menu["pair_mDa"]
        or info["inputs"] != header
    ):
        raise ValueError("Different work item")
    first = root / "loads"
    last = root / "returns"
    contents = inventory(root)
    if info["failure"] is not None:
        if (
            contents != {"loads", "entry.json"}
            or info["releases"] is not None
            or sim.audit.partial(info, first, arcs) != info["audit"]
        ):
            raise ValueError("Invalid partial run")
        return info
    if contents != {"loads", "returns", "entry.json"}:
        raise ValueError("Unexpected state folders")
    zero, rows = api.returns.access(info, "direct")
    n = sum(menu["counts"][:2])
    initial = p.positions(first, "zero.bin", zero, n)
    raw = frozen(last / "receipt.json")
    if set(raw) != set(rows) or set(info["releases"]) != set(rows):
        raise ValueError("Unexpected release list")
    expected = {"receipt.json"}
    for key, point in rows.items():
        name = key + ".bin"
        p.positions(first, name, point, n)
        answer = info["releases"][key]
        if raw[key] != {k: answer[k] for k in ("record", "failure")}:
            raise ValueError("Changed force record")
        if answer["failure"] is None:
            expected.add(name)
            p.positions(last, name, answer["record"], n)
    if inventory(last) != expected or inventory(first) != {
        "zero.bin",
        *(key + ".bin" for key in rows),
    }:
        raise ValueError("Unexpected saved endpoints")
    if again:
        part = rotor(job)
        if (
            p.audit(library, part, arcs, first, info["measurement"]) != info["audit"]
            or release.inspect(
                part, last, first, zero, initial, rows, raw, rig.Simulator.local(), library
            )
            != info["releases"]
        ):
            raise ValueError("Different audit in finished site order")
    return info


def work(task):
    args, header, job = task
    mode = args.mode
    key = job[0]
    target = args.root / mode / key
    if mode == "repeat":
        reference = inspect(args.root / "measure" / key, job, header, args.library, again=False)
    if target.is_symlink():
        raise ValueError("Linked state directory")
    if not target.exists():
        study.g.BUDGET(target.parent, args.reserve_gb, 12_000_000)
        with TemporaryDirectory(dir=target.parent, prefix=".work-") as folder:
            temp = Path(folder) / key
            temp.mkdir(mode=0o700)
            experiment(temp, job, header, args.library)
            if target.exists() or target.is_symlink():
                raise ValueError("Duplicate worker")
            temp.rename(target)
    info = inspect(target, job, header, args.library, again=False)
    if mode == "repeat" and encode(info) != encode(reference):
        raise ValueError("Independent force runs disagree")
    print(mode, key, info["failure"] or "complete", flush=True)
    return key


def execute(args, header, tasks):
    end = args.end if args.end is not None else len(tasks)
    if not 0 <= args.start < end <= len(tasks):
        raise ValueError("Need a nonempty range of distinct drawings")
    selected = tasks[args.start : end]
    if args.root.is_symlink() or (args.root / args.mode).is_symlink():
        raise ValueError("Use an isolated folder")
    (args.root / args.mode).mkdir(mode=0o700, parents=True, exist_ok=True)
    study.g.BUDGET(args.root, args.reserve_gb, 12_000_000 * len(selected))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for i, name in enumerate(pool.map(work, [(args, header, k) for k in selected])):
            if name != selected[i][0]:
                raise ValueError("Unexpected worker response")


def collect(args, tasks, header):
    if inventory(args.root) != set(MODES):
        raise ValueError("Need both runs")
    expected = {t[0] for t in tasks}
    if any(inventory(args.root / m) != expected for m in MODES):
        raise ValueError("Incomplete pair of runs")
    plan = study.read(study.PLAN, args.plan)
    seen = study.read(study.SELECT, plan["selection"])
    outcomes = springs.load(
        args.exchange_root, "test", args.exchange, seen["inventory"], plan["choices"]
    )
    by_id = {record["id"]: (record, values) for _, record, values in outcomes}
    entries = {}
    for job in tasks:
        tag, menu, options, change, _, _ = job
        row, values = by_id[menu["id"]]
        if options != row:
            raise ValueError("Different carbon choices")
        first, again = [
            inspect(args.root / m / tag, job, header, args.library, again=m == MODES[0])
            for m in MODES
        ]
        if encode(first) != encode(again):
            raise ValueError("Different repeated trial")
        entries[tag] = dict(measurement=first, spring=values[change["move"]].tolist())
        print("checked", tag, flush=True)
    return entries


def score(plan, selected, header, entries):
    ref, anchors, returns = study.baseline()
    if (
        selected["fixture"] != ref["fixture"]
        or header["protocol"] != study.PIN
        or plan["rules"] != study.PIN
        or plan["distinct"] != len(entries)
    ):
        raise ValueError("Unexpected controls")
    unique = {}
    rows = []
    recovered = []
    for i, (q, group) in enumerate(zip(selected["parents"], plan["submitted"], strict=True)):
        name = q["id"]
        parent = name + ".parent"
        if (
            group["id"] != name
            or q["prior_return"] is not returns[parent][1]
            or set(group["moves"]) != set(api.METHODS)
            or set(group["changes"]) != {str(v) for v in group["moves"].values()}
        ):
            raise ValueError("Different votes or held-out parent")
        recovered.append(q["prior_return"])
        row = {}
        for method, j in group["moves"].items():
            tag = f"{i}-{j:04d}"
            data = entries[tag]
            item = data["measurement"]
            if (
                item["inputs"] != header
                or item["tag"] != tag
                or item["move"] != j
                or item["id"] != name
                or item["pair_mDa"] != q["pair_mDa"]
                or item["carbon_sha256"] != group["changes"][str(j)]["carbon_sha256"]
                or (item["measurement"] is None) != (item["failure"] is not None)
                or item["failure"] is not None
                and item["failure"] not in lab.FAILURES
            ):
                raise ValueError("Different measured finalist")
            if tag not in unique:
                unique[tag] = api.decision(
                    anchors[parent],
                    q["arcs"],
                    item["measurement"],
                    item["releases"],
                    header["limits"],
                    data["spring"],
                )
            row[method] = unique[tag]
        rows.append(row)
    if set(entries) != set(unique):
        raise ValueError("Unexpected additional trial")
    return dict(drawings=unique, **api.summary(rows, recovered))


def read():
    path = study.RAW
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Missing or excessive measurements")
    with gzip.open(path, "rb") as stream:
        body = stream.read(LIMIT + 1)
    if len(body) > LIMIT:
        raise ValueError("Oversized trial archive")
    raw = json.loads(body)
    if encode(raw) != body:
        raise ValueError("Noncanonical trial archive")
    return raw


def finish(args, header, tasks):
    plan = study.read(study.PLAN, args.plan)
    selected = study.read(study.SELECT, plan["selection"])
    if digest(springs.REPORTS["test"]) != args.exchange:
        raise ValueError("Wrong spring measurements")
    rows = read() if args.mode == "check" else collect(args, tasks, header)
    results = score(plan, selected, header, rows)
    if args.mode == "pack":
        study.g.BUDGET(study.RAW.parent, args.output_reserve_gb, LIMIT + 2_000_000)
        body = encode(rows)
        if (
            len(body) > LIMIT
            or study.RAW.is_symlink()
            or study.RAW.exists()
            or study.REPORT.exists()
        ):
            raise ValueError("Use new outputs and check report sizes")
        rig.save(study.RAW, gzip.compress(body, mtime=0))
    if encode(rows) != encode(read()):
        raise ValueError("Archived states changed")
    note = dict(
        version="flexible-exchange-results-1",
        inputs=header,
        choices=plan["choices"],
        selection=plan["selection"],
        spring=args.exchange,
        raw=digest(study.RAW),
        **results,
    )
    study.write(study.REPORT, note, args.mode != "pack")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=(*MODES, "pack", "verify", "check"))
    cli.add_argument("--plan", required=True)
    cli.add_argument("--root", type=Path, default=study.ROOT)
    cli.add_argument("--exchange-root", type=Path, default=springs.ROOT)
    cli.add_argument("--exchange")
    cli.add_argument("--library", type=Path)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--end", type=int)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    if args.mode != "check" and (not args.library or digest(args.library) != p.original.LIBRARY):
        cli.error("Use the original LAMMPS library")
    if args.mode in MODES:
        if args.exchange:
            cli.error("Spring report not used for force measurements")
    elif args.start or args.end is not None or not args.exchange:
        cli.error("Grade all measurements together with --exchange")
    header = conditions(args.plan)
    tasks = study.jobs(args.plan)
    if args.mode in MODES:
        execute(args, header, tasks)
    else:
        finish(args, header, tasks)


if __name__ == "__main__":
    main()
