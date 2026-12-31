"""Paired motion screens of three prospectively ranked sets of complete gears."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

from atompile import cut_candidates as c
from atompile.fetch import digest

from . import launch_refinement as fine
from . import neighbor_trials as history

search = history.search
encode = history.encode
PHASES = history.PHASES


def propose():
    """Read both repair lists for exclusions. The scores come from the old training split."""
    c.settings()
    old = search.load(c.study.OLD)
    panel = search.load(c.study.PLAN)
    population = search.raw(search.TAPE, search.LIMIT)
    earlier = [w for row in population[: c.s.ROUNDS + 1] for w, _ in row]
    drawings = c.previous(earlier, old, panel["drafts"])
    coefficients = search.load(c.study.DEV)
    if coefficients["rules"] != c.study.PIN or coefficients["coefficient_scale"] != c.m.SCALE:
        raise ValueError("Wrong source for signed scores")
    return c.prepare(drawings, search.previous.excluded(), coefficients["weights"])


def plan(verify):
    if c.PLAN.is_symlink() or c.PLAN.exists() != verify:
        raise ValueError("Use a new output path or validate an existing candidate list")
    a = propose()
    search.src.write_once(c.PLAN, encode(a), verify)
    print(c.PLAN, digest(c.PLAN), a["prior_words"], a["rotations"], a["common"], flush=True)
    for name, group in a["arms"].items():
        print(name, group["considered"], group["rows"][0], flush=True)


def identity(pin):
    if c.PLAN.is_symlink() or digest(c.PLAN) != pin:
        raise ValueError("Supply the published drawing plan")
    a = propose()
    search.src.write_once(c.PLAN, encode(a), True)
    cfg, controls = search.inputs()
    if (
        cfg["grids"][1:] != [[2, 2], [1, 1], [1, 1]]
        or cfg["intervals_fs"][1:] != [20, 5, 1.25]
        or search.paired.INTERVAL != 0.00125
    ):
        raise ValueError("Changed measurement schedule")
    return (
        a,
        dict(
            version="cut-order-1",
            rules=c.PIN,
            plan=pin,
            study=search.header(),
            implementation=digest(Path(__file__)),
            reader=digest(Path(c.__file__)),
        ),
        controls,
    )


def batches(names, kind):
    n = c.WIDTH[kind]
    target = c.COUNT if kind == "screen" else c.KEEP
    if len(names) != target or len(set(names)) != target or target % n:
        raise ValueError("Different qualification budget")
    return {f"{i // n:03d}.json": names[i : i + n] for i in range(0, len(names), n)}


def transfer(path, item, write=False):
    if path.is_symlink():
        raise ValueError("Unsafe measurements path")
    search.src.write_once(path, encode(item), not write)


def block(folder, header, kind, arm, name, words, calculate=None):
    dest = folder / name
    if folder.is_symlink() or dest.is_symlink():
        raise ValueError("Unexpected output location")
    fresh = not dest.exists()
    if fresh:
        if calculate is None:
            raise ValueError("Missing launch measurements")
        rows = calculate(words)
    else:
        rows = search.load(dest, c.LIMIT)["rows"]
    c.read(words, rows, kind)
    doc = dict(study=header, kind=kind, arm=arm, rows=rows)
    transfer(dest, doc, fresh)
    return rows


def folder_for(root, phase, kind, arm):
    if phase not in PHASES or arm not in c.ARMS or kind not in c.WIDTH:
        raise ValueError("Unexpected phase or method")
    dest = root
    for name in (phase, kind, arm):
        if dest.is_symlink():
            raise ValueError("Unsafe results directory")
        dest = dest / name
    if dest.is_symlink():
        raise ValueError("Unsafe arm directory")
    return dest


def panel(root, head, phase, kind, arm, words, calculate=None):
    folders = folder_for(root, phase, kind, arm)
    chunks = batches(words, kind)
    reverse = phase == "repeat"
    if calculate is not None:
        folders.mkdir(mode=0o700, parents=True, exist_ok=True)
    if reverse:
        prior = folder_for(root, "measure", kind, arm)
    rows = {}
    for key, group in reversed(chunks.items()) if reverse else chunks.items():
        if reverse:
            previous = block(prior, head, kind, arm, key, group)
        result = block(folders, head, kind, arm, key, group, calculate)
        if reverse and previous != result:
            raise ValueError("The repeat changed one or more trajectories")
        rows[key] = result
        if calculate is not None:
            print(phase, kind, arm, len(rows), "of", len(chunks), flush=True)
    if set(chunks) != {p.name for p in folders.iterdir()}:
        raise ValueError("Unexpected files in result block")
    return [item for name in chunks for item in rows[name]]


def assigned(plan, data, kind, arm):
    names = c.words(plan, arm)
    if kind == "screen":
        return names
    return c.select(c.read(names, data[arm]["screen"], "screen"))


def measure(phase, root, pin, fields, workers, reserve):
    if (
        phase not in PHASES
        or root.is_symlink()
        or fields.is_symlink()
        or root.resolve().is_relative_to(fields.resolve())
        or fields.resolve().is_relative_to(root.resolve())
        or type(workers) is not int
        or not 1 <= workers <= 10
    ):
        raise ValueError("Use separate fields and results with one to ten workers")
    plan, head, names = identity(pin)
    reverse = phase == "repeat"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if reverse:
        collect(root, plan, head, "measure")
    search.m.f.budget(root, reserve, 12 * c.LIMIT)
    controls = search.controls(names)
    source = search.src.load(head["study"]["fields"], fields)
    search.sim.native()
    search.x.reference()
    data = {k: {} for k in c.ARMS}
    for kind in c.WIDTH:
        step = 2 if kind == "screen" else 1
        grid = search.x.reduce_fields(source, step, step)
        for key in reversed(c.ARMS) if reverse else c.ARMS:
            search.m.f.budget(root, reserve, 6 * c.LIMIT)
            words = assigned(plan, data, kind, key)

            def calculate(names, kind=kind, fields=grid):
                if kind == "screen":
                    return search.batch(1, names, fields, workers, controls, reverse)
                return fine.compute(names, fields, controls, workers, reverse)

            data[key][kind] = panel(root, head, phase, kind, key, words, calculate)
        del calculate, grid
    c.compare(plan, data)


def collect(root, plan, head, phase):
    data = {k: {} for k in c.ARMS}
    top = root / phase
    if root.is_symlink() or top.is_symlink() or {p.name for p in top.iterdir()} != set(c.WIDTH):
        raise ValueError("Different measurement stages")
    for kind in c.WIDTH:
        if (top / kind).is_symlink() or {p.name for p in (top / kind).iterdir()} != set(c.ARMS):
            raise ValueError("Different methods in saved launch calculations")
        for key in c.ARMS:
            words = assigned(plan, data, kind, key)
            data[key][kind] = panel(root, head, phase, kind, key, words)
    return data


def archive(phase, pin, root, reserve):
    if phase not in ("record", "verify", "check"):
        raise ValueError("Invalid submission stage")
    fresh = phase == "record"
    if any(p.is_symlink() or fresh == p.exists() for p in (c.RAW, c.SELECTION)):
        raise ValueError("Choose an empty destination or verify an existing selection")
    plan, head, _ = identity(pin)
    if phase == "check":
        data = search.raw(c.RAW, c.LIMIT)
    else:
        if root.is_symlink() or {p.name for p in root.iterdir()} != set(PHASES):
            raise ValueError("Need exactly two launch runs")
        data = collect(root, plan, head, "measure")
        second = collect(root, plan, head, "repeat")
        if second != data:
            raise ValueError("Inconsistent launches")
    result = c.compare(plan, data)
    blob = encode(data)
    if len(blob) > c.LIMIT:
        raise ValueError("Recording too large")
    if fresh:
        search.m.f.budget(c.RAW.parent, reserve, 2 * c.LIMIT)
        search.src.write_once(c.RAW, gzip.compress(blob, mtime=0), False)
    if search.raw(c.RAW, c.LIMIT) != data:
        raise ValueError("Different public observations")
    summary = dict(
        **head, **result, archive=digest(c.RAW), payload=hashlib.sha256(blob).hexdigest()
    )
    transfer(c.SELECTION, summary, fresh)
    print(c.SELECTION, digest(c.SELECTION), summary["launches"], summary["proposals"], flush=True)
    return summary
