"""Refine registered nominations. Use the same opening, motor and direction throughout."""

from __future__ import annotations

import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import inspection_checks as assess
from atompile.fetch import digest

from . import protected_checks as old

p, c = assess.p, assess.c
fine, m, s = old.fine, old.m, old.s
encode, raw = old.encode, old.raw
STEPS = Path("reports/inspection-steps.json")
FORCES = Path("reports/inspection-direct.json")
LIMIT = 6_000_000
ORIGINAL = "8743ee007f2768696f2f1f7386367be680f76a664072063df3f435377c75540f"


def cases(pin, short):
    doc = c.bound(p.PICKS, pin)
    panel, _, submissions = c.verify_picks(doc["plan"], pin)
    rows, votes = assess.sample(panel["drafts"], submissions["observed"]["tester"], small=short)
    return (
        rows,
        votes,
        dict(
            protocol=p.PIN,
            plan=doc["plan"],
            submissions=pin,
            # Preserve the full drawing order, including which edit goes with which probe.
            names=[w for row in rows for w in row],
            probes=p.game.stamp({k: v.tolist() for k, v in votes.items()}),
            read=digest(Path(assess.__file__)),
            simulate=digest(Path(__file__)),
            previous=digest(Path(old.__file__)),
        ),
    )


def setup(pin, direct, live):
    rows, votes, note = cases(pin, direct)
    if direct:
        _, config = m.identity(live)
        keys = assess.selected(rows, votes)
        if set(note["names"]) & set(config["names"]):
            raise ValueError("An earlier launch occurs here")
        return (
            rows,
            votes,
            dict(
                **note,
                version="inspection-direct-1",
                base=config,
                starts=len(keys),
                ordered=p.game.stamp(keys),
            ),
            keys,
        )
    cfg, known = s.inputs()
    if (
        cfg["grids"][2:] != [[1, 1], [1, 1]]
        or cfg["intervals_fs"][2:] != [5, 1.25]
        or s.paired.INTERVAL != 0.00125
        or fine.io.settings()["fields"] != cfg["fields"]
    ):
        raise ValueError("Changed contact resolution")
    return (
        rows,
        votes,
        dict(
            **note,
            version="inspection-steps-1",
            reference=s.header(),
            compute=digest(Path(fine.previous.__file__)),
        ),
        s.controls(known),
    )


def probe(step, word, code, saved=None):
    """Select just one of the eight physical launches from the original complete solver."""
    if step not in assess.PANELS:
        raise ValueError("Unexpected timestep")
    opening, motor, state = p.screen.pilot.start(code)
    tooth, _, clock = m.scoring.indices(opening)
    mode = m.f.mode(step)
    gear, _ = m.p.assembly(word)
    rig = m.Rig(word, gear, opening)
    ordered = list(m.f.cases(2, tooth))
    drive, sign, case = ordered[code % 8]
    if (
        (drive, sign) != (motor, state)
        or len(ordered) != 8
        or abs(case["load_pn_nm"]) != m.q.t.settings()["load_pN_nm"]
    ):
        raise ValueError("Wrong start, brake or motor")
    result = m.m.rows.launch(rig, case, mode, motor) if saved is None else saved["result"]
    m.m.rows.check(rig, case, mode, motor, result)
    if (motor == "torque" or result["status"] != "unseated") and result["clock"] != clock:
        raise ValueError("Different opening")
    outcome = m.scoring.g.measure(
        dict(key=[step, word, 2, tooth, motor, state], result=result),
        m.f.settings(),
        gear.follower.inertia,
    )
    record = dict(drive=motor, start=state, result=result)
    if saved is not None and encode(saved) != encode(record):
        raise ValueError("Unexpected probe record")
    return record, bool(outcome["ok"])


def control(live):
    if digest(m.REPORT) != ORIGINAL:
        raise ValueError("Changed direct check")
    _, config = m.identity(live)
    ref = s.load(m.REPORT)
    if ref["archive"] != digest(m.LAUNCHES):
        raise ValueError("Changed direct record")
    word = config["names"][2]
    rows = m.common.read(m.LAUNCHES, m.common.LIMIT)
    compared = []
    for step in assess.PANELS:
        for opening in (3, 12):
            group = next(row for row in rows if row["key"] == [step, opening, word])
            for j, expected in enumerate(group["records"]):
                code = opening * 8 + j
                rec, ok = probe(step, word, code, None if live else expected)
                if encode(rec) != encode(expected):
                    raise ValueError("Selected launch disagrees with the eight-start solver")
                compared.append([step, word, code, rec, ok])
    if len(compared) != 32:
        raise ValueError("Expected all 32 controls")
    print(word, len(compared), sum(row[-1] for row in compared), p.game.stamp(compared))


def batches(jobs, direct):
    n = len(jobs)
    if (
        n != len(set(jobs))
        or (direct and not 98 <= n <= 4 * c.D * len(p.DETAIL))
        or (not direct and n != assess.N * (c.D + 1))
    ):
        raise ValueError("Incorrect set of physical tasks")
    size = 8 if direct else fine.WIDTH
    return {f"panel-{i // size:03d}.json": jobs[i : i + size] for i in range(0, n, size)}


def direct_bits(keys, records):
    flags = {k: {} for k in assess.PANELS}
    for (word, code), item in zip(keys, records, strict=True):
        if len(item) != 4 or item[:2] != [word, code] or type(item[1]) is not int:
            raise ValueError("Different inspected start")
        for panel, saved in zip(assess.PANELS, item[2:], strict=True):
            _, ok = probe(panel, word, code, saved)
            flags[panel][word, code] = ok
    return flags


def solve(keys, workers, reverse):
    order = -1 if reverse else 1

    def one(key):
        word, code = key
        measurements = [probe(step, word, code)[0] for step in assess.PANELS[::order]]
        return [word, code, *measurements[::order]]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, keys[::order]))[::order]


def read_block(path, stamp, tasks, direct):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Unexpected trial link")
    block = s.load(path, LIMIT)
    values = block["readings"]
    if direct:
        direct_bits(tasks, values)
    else:
        fine.assess.read(values, tasks)
    s.src.write_once(path, encode(dict(header=stamp, readings=values)), True)
    return values


def measure(args):
    root = args.root
    direct = args.kind == "direct"
    phase = args.phase
    reverse = old.require(root, phase, args.workers)
    _, _, meta, extra = setup(args.picks, direct, True)
    if not direct:
        fields = args.fields
        if (
            fields.is_symlink()
            or root.resolve().is_relative_to(fields.resolve())
            or fields.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("Separate output and contact cache")
        s.sim.native()
        s.x.reference()
        full = s.x.reduce_fields(s.src.load(meta["reference"]["fields"], fields), 1, 1)
    stamp = p.game.stamp(meta)
    blocks = batches(extra if direct else meta["names"], direct)
    if reverse and {x.name for x in (root / "measure").iterdir()} != set(blocks):
        raise ValueError("Complete the first traversal")
    top = old.directory(root, phase, args.reserve_gb)
    for i, name in enumerate(reversed(blocks) if reverse else blocks, 1):
        path = top / name
        tasks = blocks[name]
        if not path.exists():
            m.f.budget(root, args.reserve_gb, 2 * LIMIT)
            if direct:
                data = solve(tasks, args.workers, reverse)
            else:
                data = fine.compute(tasks, full, extra, args.workers, reverse)
            s.src.write_once(path, encode(dict(header=stamp, readings=data)), False)
        batch = read_block(path, stamp, tasks, direct)
        if reverse:
            repeated = read_block(root / "measure" / name, stamp, tasks, direct)
            if encode(batch) != encode(repeated):
                raise ValueError("Different measurements on repeat")
        print(phase, args.kind, i, "of", len(blocks), len(tasks), "tasks", flush=True)


def collect(root, meta, keys, direct):
    blocks = batches(keys, direct)
    stamp = p.game.stamp(meta)
    if (
        root.is_symlink()
        or {q.name for q in root.iterdir()} != set(m.PHASES)
        or any(
            (root / key).is_symlink() or {q.name for q in (root / key).iterdir()} != set(blocks)
            for key in m.PHASES
        )
    ):
        raise ValueError("Unregistered observations")
    rows = []
    for name, tasks in blocks.items():
        a, b = (read_block(root / key / name, stamp, tasks, direct) for key in m.PHASES)
        if encode(a) != encode(b):
            raise ValueError("Independent launches do not match")
        rows.extend(a)
    return rows


def archive(args):
    direct = args.kind == "direct"
    out = FORCES if direct else STEPS
    record = old.destination(out, args.phase)
    groups, votes, meta, extra = setup(args.picks, direct, False)
    keys = extra if direct else meta["names"]
    archive = raw(out)
    payload = (
        s.raw(archive, LIMIT) if args.phase == "check" else collect(args.root, meta, keys, direct)
    )
    if direct:
        actual = direct_bits(keys, payload)
        ref = c.bound(STEPS, args.refinement)
        if (
            ref["submissions"] != args.picks
            or ref["archive"] != digest(raw(STEPS))
            or ref["protocol"] != p.PIN
        ):
            raise ValueError("Wrong fine grid comparison")
        measurements = s.raw(raw(STEPS), LIMIT)
        if ref["payload"] != p.game.stamp(measurements):
            raise ValueError("Different estimated results")
        lookup = fine.assess.read(measurements, ref["names"])
        short = {key: lookup[key] for key in meta["names"]}
        scores = assess.measured(groups, votes, short, actual)
        meta["refinement"] = args.refinement
        n = len(keys) * 2
    else:
        fine.validate_controls(extra, payload)
        lookup = fine.assess.read(payload, keys)
        scores = assess.calculated(groups, votes, lookup)
        n = len(keys) * 2 * c.T
    if record:
        data = encode(payload)
        if len(data) > LIMIT:
            raise ValueError("Excessive launch record")
        m.f.budget(out.parent, args.reserve_gb, 2 * LIMIT)
        s.src.write_once(archive, gzip.compress(data, mtime=0), False)
    if encode(s.raw(archive, LIMIT)) != encode(payload):
        raise ValueError("Changed trial data")
    return old.save(
        out,
        dict(**meta, recorded=n, repeated=n, payload=p.game.stamp(payload), results=scores),
        record,
    )
