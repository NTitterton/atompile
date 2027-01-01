"""Vary grid, inertia calculation and timestep on the same accepted repairs."""

from __future__ import annotations

import argparse
import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile import repair_sensitivity as scoring
from atompile.fetch import digest
from nanollm.workshop import motion_search as search

x, sim, s = search.x, search.sim, scoring.s
freeze = search.src.write_once
REPORTS = Path("reports")
PLAN = REPORTS / "repair-sensitivity-plan.json"
FINAL = REPORTS / "repair-sensitivity.json"
RAW = REPORTS / "repair-sensitivity.json.gz"
SIZE = 8
LIMIT = 1_500_000


def load(pin, name):
    p = REPORTS / name
    if p.is_symlink() or not p.is_file() or digest(p) != pin:
        raise ValueError("Different protected-start record")
    if name.endswith(".gz"):
        return search.raw(p, scoring.panel.LIMIT)
    return search.load(p, scoring.panel.LIMIT)


def inputs():
    cfg = scoring.settings()
    records = {k: load(v, k) for k, v in cfg["sources"].items()}
    manifest = records["preserve-repairs-dataset.json"]
    primary = records["protected-starts.json"]
    fine = records["protected-steps.json"]

    def previous(name):
        return load(manifest["raw" if name.endswith(".gz") else "sources"][name], name)

    drafts = previous("protected-drawings.json")["drafts"]
    actions = previous("protected-choices.json")["actions"]["observed"]
    initial, edits, refined = [
        previous("protected-" + k + ".json.gz") for k in ("initial", "alternatives", "steps")
    ]
    cases, reference = scoring.choose(cfg, drafts, actions, initial, edits, refined)
    settings, controls = search.inputs()
    active = set(controls) | set(s.STATIC.values())
    if (
        active.intersection(reference)
        or len(drafts) != 2048
        or len(set(drafts)) != len(drafts)
        or settings["grids"][1:3] != cfg["settings"]["contact_grid"]
        or settings["intervals_fs"][1:3] != cfg["settings"]["step"]
        or primary["picks"] != manifest["sources"]["protected-choices.json"]
        or fine["score"] != cfg["sources"]["protected-starts.json"]
        or fine["reference"] != search.header()
        or fine["archive"] != manifest["raw"]["protected-steps.json.gz"]
    ):
        raise ValueError("The calibration set or numerical model changed")
    setup = dict(
        version=cfg["version"],
        plan=scoring.PIN,
        engine=search.header(),
        analysis=digest(Path(scoring.__file__)),
        runner=digest(Path(__file__)),
        cases=cases,
        controls=reference,
        inertia={
            w: [float(settings[1]).hex() for settings in parameters(w)] for w in sorted(reference)
        },
        grid={
            k: list(sim.shape(*g))
            for k, g in zip(("reduced", "full"), cfg["settings"]["contact_grid"], strict=True)
        },
        schedules=list(scoring.LEVELS),
        starts=len(reference) * len(scoring.LEVELS) * s.N,
    )
    return cfg, setup


def fields(path, cfg):
    sim.native()
    x.reference()
    source = search.src.load(search.header()["fields"], path)
    return [x.reduce_fields(source, *choice) for choice in cfg["settings"]["contact_grid"]]


def parameters(w):
    first = x.params(w, rebuild=False)
    second = x.params(w, rebuild=True)
    if not np.array_equal(first[[0, 2, 3, 4]], second[[0, 2, 3, 4]]) or not np.allclose(
        first, second, atol=0, rtol=1e-12
    ):
        raise ValueError("An extra assembly parameter changed")
    return first, second


def simulate(word, params, grids, reverse, reference):
    order = -1 if reverse else 1
    keys = list(range(s.N))[::order]
    outcomes = {}
    for i in (0, 1)[::order]:
        grid = grids[i].prepare(word)
        for j in (0, 1)[::order]:
            for h in (0, 1)[::order]:
                code = f"{i}{j}{h}"
                raw = sim.drive(grid, params[j], (20, 5)[h], keys)[::order]
                result = s.tally(raw).pack()
                if code in reference and result != reference[code]:
                    raise ValueError("Changed historical measurement")
                outcomes[code] = result
    return [word, outcomes]


def panels(reference):
    names = sorted(reference)
    return [
        (f"block-{i // SIZE:03d}.json", names[i : i + SIZE]) for i in range(0, len(names), SIZE)
    ]


def read(path, pin, names, reference):
    doc = search.load(path, 140000)
    if set(doc) != {"plan", "rows"} or doc["plan"] != pin or [x[0] for x in doc["rows"]] != names:
        raise ValueError("Altered panel")
    for w, outcomes in doc["rows"]:
        if set(outcomes) != set(scoring.LEVELS):
            raise ValueError("Incomplete measurements")
        for key, row in outcomes.items():
            s.Outcome.unpack(row)
            if key in reference[w] and row != reference[w][key]:
                raise ValueError("Unmatched panel endpoint")
    return doc["rows"]


def measure(args, cfg, reference):
    root = args.root
    if (
        root.is_symlink()
        or args.fields.is_symlink()
        or root.resolve().is_relative_to(args.fields.resolve())
        or args.fields.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Use a separate working directory")
    folder = root / args.mode
    previous = root / "measure"
    if folder.is_symlink() or previous.is_symlink():
        raise ValueError("Unexpected output link")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    repeat = args.mode == "repeat"
    step = -1 if repeat else 1
    panels_in_order = panels(reference)
    if repeat and {p.name for p in previous.iterdir()} != {k for k, _ in panels_in_order}:
        raise ValueError("Missing measurements for comparison")
    grids = fields(args.fields, cfg)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, (label, names) in enumerate(panels_in_order[::step], 1):
            file = folder / label
            search.m.f.budget(root, args.reserve_gb, 3_000_000)
            if not file.exists():
                jobs = [(w, parameters(w), grids, repeat, reference[w]) for w in names[::step]]
                rows = list(pool.map(run, jobs))[::step]
                blob = search.encode(dict(plan=args.plan, rows=rows))
                if repeat:
                    freeze(previous / label, blob, True)
                freeze(file, blob, False)
            records = read(file, args.plan, names, reference)
            if repeat:
                freeze(previous / label, search.encode(dict(plan=args.plan, rows=records)), True)
            print(args.mode, n, "of", len(panels_in_order), label, flush=True)


def run(args):
    return simulate(*args)


def collect(root, pin, reference):
    todo = panels(reference)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected measurements")
    both = []
    for phase in ("measure", "repeat"):
        folder = root / phase
        if folder.is_symlink() or {p.name for p in folder.iterdir()} != {name for name, _ in todo}:
            raise ValueError("Different sweep inventory")
        rows = []
        for label, names in todo:
            rows.extend(read(folder / label, pin, names, reference))
        both.append(rows)
    if both[0] != both[1]:
        raise ValueError("Unmatched repeat")
    return both[0]


def archive(cfg, setup, args):
    save = args.mode == "record"
    checking = args.mode == "check"
    if RAW.is_symlink() or FINAL.is_symlink() or save and (RAW.exists() or FINAL.exists()):
        raise ValueError("Expected new archive paths")
    reference = setup["controls"]
    if not checking:
        rows = collect(args.root, args.plan, reference)
        if save:
            search.m.f.budget(REPORTS, args.output_reserve_gb, LIMIT * 3)
            data = search.encode(rows)
            if len(data) > LIMIT:
                raise ValueError("Oversized archive")
            freeze(RAW, gzip.compress(data, mtime=0), False)
        if rows != search.raw(RAW, LIMIT):
            raise ValueError("Different saved measurements")
    rows = search.raw(RAW, LIMIT)
    inertia = scoring.check_inertia(setup["inertia"], rows)
    summary = scoring.results(cfg, setup["cases"], reference, rows)
    result = dict(
        version=setup["version"],
        plan=args.plan,
        raw=digest(RAW),
        recorded=setup["starts"],
        repeated=setup["starts"],
        grades=summary,
        inertia=inertia,
    )
    freeze(FINAL, search.encode(result), not save)
    print(digest(FINAL), result["recorded"], summary["pooled"]["primary"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "mode", choices=("plan", "inspect", "measure", "repeat", "record", "verify", "check")
    )
    ap.add_argument("--plan")
    ap.add_argument("--fields", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    ap.add_argument("--root", type=Path, default=Path("runs/repair-sensitivity"))
    ap.add_argument("--reserve-gb", type=float, default=12)
    ap.add_argument("--output-reserve-gb", type=float, default=10)
    args = ap.parse_args()
    cfg, setup = inputs()
    if args.mode == "plan":
        if args.plan or PLAN.exists() or PLAN.is_symlink():
            ap.error("Use a fresh plan path")
        search.m.f.budget(REPORTS, args.output_reserve_gb, 3 * LIMIT)
        freeze(PLAN, search.encode(setup), False)
    elif not args.plan or PLAN.is_symlink() or digest(PLAN) != args.plan:
        ap.error("Use the published sensitivity plan")
    freeze(PLAN, search.encode(setup), True)
    if args.mode in ("plan", "inspect"):
        print(digest(PLAN), setup["starts"], len(setup["controls"]), setup["grid"])
    elif args.mode in ("measure", "repeat"):
        if args.fields is None:
            ap.error("Specify the validated contact fields")
        measure(args, cfg, setup["controls"])
    else:
        archive(cfg, setup, args)


if __name__ == "__main__":
    main()
