"""Assemble every fixed gear and measure the new displacements without altering the drawings."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import fixed_rim as study

f = study.sweep.f
a, c, g, t = study.a, study.c, study.g, f.t
PLAN = Path("reports/fixed-rim-plan.json")
WINNER = "d7bc4ca45bcb1cdd4c2566d3e93bbb6f83977a304362851c2d23c5eeec9fb58e"
CHECK = 64
N = 64
CUTOFF = 10.2 + 1e-8


def offsets():
    return tuple(tuple(row) for row in study.settings()["offsets_mA"])


def location(i):
    offset, register = divmod(g.integer(i, N), 8)
    x, y = offsets()[offset]
    return 81500 + x, -5750 + y, register


def levels():
    cfg = study.settings()
    return g.levels(cfg["load_first"], cfg["magnitudes"])


def program(decisions):
    return {name: row["word"] for name, row in decisions.items()}


def restorations(pair):
    """Return each subset of the five edits. Bits index changed positions in increasing order."""
    old, new = pair["1"], pair["16"]
    if old != "0" * 16 or new != "3000000000033303":
        raise ValueError("The post-training diagnostic is specific to these committed shapes")
    sites = [j for j in range(16) if old[j] != new[j]]
    words = []
    for i in range(2 ** len(sites)):
        digits = list(old)
        for k, j in enumerate(sites):
            if i >> k & 1:
                digits[j] = new[j]
        words.append("".join(digits))
    return sites, words


def identity():
    return {
        **study.source(),
        **a.modules(study, f, t, f.p, f.m, t.parts),
        __name__: digest(Path(__file__)),
    }


def plan(pin):
    if pin != WINNER:
        raise ValueError("Use the designs committed before the new measurements")
    f.check()
    cfg = study.settings()
    designs = study.locked(pin)["designs"]
    assignment = {key: program(rows) for key, rows in designs.items()}
    sites, swaps = restorations(assignment["fixed"])
    words = sorted(set(swaps).union(*(set(d.values()) for d in assignment.values())))
    blocked = g.balance(study.sweep.verify_file(study.LEDGER, study.sweep.LEDGER)["drift_ids"])
    inspected = {}
    for word in words:
        mesh, info = f.p.assembly(word)
        if (
            g.read(word) in blocked
            or not f.p.eligible(word)
            or info["mass_mDa"] != cfg["mass_mDa"]
            or info["period"] != study.search.period(word)
            or info["name"] != word
            or info["interior"] != "240317-refresh-296"
            or info["program"] != [g.MASKS[int(x)] for x in word]
            or 81.4 - mesh.driver.radius - 32 <= CUTOFF
        ):
            raise ValueError("Drawing is ineligible or material interface changed")
        inspected[word] = info
    jobs = []
    for i in range(N):
        span, axial, register = location(i)
        main = sorted(set(assignment["fixed"].values()) | set(assignment[str(register)].values()))
        jobs.append(
            dict(
                site=i,
                span_mA=span,
                axial_mA=axial,
                register=register,
                main=main,
                words=sorted(set(main) | set(swaps)),
            )
        )
    return dict(
        version="fixed-rim-plan-1",
        spec=study.SPEC,
        source=identity(),
        designs=pin,
        binary=f.source(),
        loads=list(levels()),
        phases=cfg["phases_64"],
        angles=cfg["angles"],
        assignments=assignment,
        positions=sites,
        subsets=swaps,
        geometries=inspected,
        jobs=jobs,
        direct_stride=CHECK,
        slop=cfg["slop_ticks"],
    )


def fixed(pin, seal):
    expected = study.sweep.verify_file(PLAN, seal)
    if expected != plan(pin):
        raise ValueError("Changed geometry, design, kernel or placement")
    return expected


def reachable(xyz, angle, shift, other_radius, swing):
    """Keep an overestimate of all points close enough for at least one lag."""
    x, y = xyz[:, :2].T
    dx = x * np.cos(angle) - y * np.sin(angle) + shift
    dy = x * np.sin(angle) + y * np.cos(angle)
    # For any two poses, chord length is at most radius times absolute rotation.
    reach = other_radius + CUTOFF + swing * np.hypot(x, y)
    return dx * dx + dy * dy <= reach * reach


def section(rotor, ids):
    atoms = rotor.atoms
    if not ids.any():
        raise ValueError("Unexpected empty contact region")
    return t.contact_subset(rotor, t.c.Atoms(atoms.numbers[ids], atoms.xyz[ids]))


@lru_cache(maxsize=1)
def geometry():
    base, groups = f.meshes()
    radius = max(
        [
            base.follower.radius,
            *(option.follower.radius for choices in groups for option in choices),
        ]
    )
    return base, groups, radius, base.driver.radius


def fields(poses, digits):
    """Only share additive contact fields. Locate every gear's stationary response separately."""
    base, groups, rb, ra = geometry()
    alpha, beta, d, _ = poses[len(poses) // 2]
    swing = float(np.max(np.abs(poses[:, 1] - beta)))
    if d - ra - 32 <= CUTOFF or not np.all(poses[:, [0, 2, 3]] == poses[0, [0, 2, 3]]):
        raise ValueError("Invalid pose family")
    driver = section(base.driver, reachable(base.driver.atoms.xyz, alpha, -d, rb, 0.0))
    follower = section(base.follower, reachable(base.follower.atoms.xyz, beta, d, ra, swing))
    fixed = t.parts.Mesh(driver, follower).contacts(poses)
    patches = {}
    for i, choices in enumerate(groups):
        table = None
        for option in np.unique(digits[:, i]):
            patch = choices[option].follower
            if not reachable(patch.atoms.xyz, beta, d, ra, swing).any():
                continue
            field = t.parts.Mesh(driver, patch).contacts(poses)
            if (field[:, 7] == 1000).all():
                if field[:, :6].any() or not (field[:, 6] == 1000).all():
                    raise ValueError("Unexpected empty contact component")
                continue
            if table is None:
                table = np.zeros((4, *field.shape))
                table[:, :, 6:] = 1000
            table[option] = field
        if table is not None:
            patches[i] = table
    projected = digits[:, list(patches)]
    if not patches:
        return fixed[None], np.zeros(len(digits), dtype=int)
    unique, back = np.unique(projected, axis=0, return_inverse=True)
    return t.combine(fixed, patches, unique), back.reshape(-1)


def turn(i, j):
    """Two grids at one and three quarter intervals. The interleaved order has stride 1/32."""
    g.integer(i, N)
    return (2 * g.integer(j, 512) + 1) / 64


def direct_positions(site, index, main):
    if main:
        return {(site * 7 + k * CHECK + k % 2) % 512 for k in range(512 // CHECK)}
    return {(site * 7 + index * 19) % 512}


def read_angle(loc, time, lag, loads, seq):
    base = geometry()[0]
    poses = f.coords(base, loc, time, lag)
    table, back = fields(poses, seq)
    response = f.interpolate(lag, table, loads, base.follower.period)
    return response[back], poses, len(table)


def direct(word, lag, poses, loads):
    mesh = f.p.assembly(word)[0]
    return f.interpolate(lag, mesh.contacts(poses)[None], loads, mesh.follower.period)[0]


def sample(job, torques, repeat, slop):
    site = job["site"]
    loc = (job["span_mA"], job["axial_mA"], job["register"], 0)
    lag = t.lag_grid()
    loads = np.array(torques, dtype=np.int64)
    words = job["words"]
    seq = np.asarray([c.ring.digits(g.read(w)) for w in words])
    output = np.empty((len(words), 512, len(loads)), dtype="<i4")
    control = {}
    for k, word in enumerate(words):
        for j in direct_positions(site, k, word in job["main"]):
            control.setdefault(j, []).append(k)
    tally = dict(total=0, stops=0, different=0, maximum_ticks=0, curves=0)
    if repeat:
        loads = loads[::-1]
    for j in range(512)[:: -1 if repeat else 1]:
        readings, poses, curves = read_angle(loc, turn(site, j), lag, loads, seq)
        output[:, j, :: (-1 if repeat else 1)] = readings
        tally["curves"] += curves
        for k in control.get(j, ()):
            full = direct(words[k], lag, poses, loads)
            info = f.compare(full, readings[k], slop)
            for name in ("total", "stops", "different"):
                tally[name] += info[name]
            tally["maximum_ticks"] = max(tally["maximum_ticks"], info["maximum_ticks"])
    c.valid(output)
    return output, tally


def paths(root, j):
    g.integer(j, N)
    return root / f"grid-{j:02d}.bin", root / f"check-{j:02d}.json"


def size(job):
    return len(job["words"]) * 512 * 36 * 4


def one(args):
    root, job, torques, repeat, slop = args
    path, check = paths(root, job["site"])
    if path.is_symlink() or check.is_symlink():
        raise ValueError("Linked measurement file")
    if not repeat and path.is_file() and check.is_file() and path.stat().st_size == size(job):
        return
    output, tally = sample(job, torques, repeat, slop)
    if output.nbytes != size(job):
        raise ValueError("Unexpected load readings")
    a.scan.write_once(path, output.tobytes(), repeat)
    a.scan.write_once(check, a.WRITE(tally), repeat)


def run(root, report, n, repeat, reserve, start=0, end=N):
    if root.is_symlink() or not 1 <= n <= 8 or not 0 <= start < end <= N:
        raise ValueError("Choose a real output directory, a valid range and one to eight workers")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    a.m.f.budget(root, reserve, sum(size(x) + 500 for x in report["jobs"]))
    lock = root / "settings.json"
    a.scan.write_once(lock, a.WRITE(report), repeat)
    tasks = [
        (root, row, report["loads"], repeat, report["slop"]) for row in report["jobs"][start:end]
    ]
    if repeat:
        for row in tasks:
            if not all(p.is_file() for p in paths(root, row[1]["site"])):
                raise ValueError("Incomplete first pass")
    run_key = "repeat" if repeat else "measure"
    with ProcessPoolExecutor(max_workers=n) as pool:
        for i, _ in enumerate(pool.map(one, tasks), start=1):
            print(run_key, start, end, i, "of", len(tasks), flush=True)
    if repeat:
        measured = inventory(root, report, start, end)
        filename = root / f"repeat-{start}-{end}.json"
        a.scan.write_once(filename, a.WRITE(measured), False)


def inventory(root, report, start=0, end=N):
    if (root / "settings.json").read_bytes() != a.WRITE(report):
        raise ValueError("Unexpected fixed assignment")
    rows = []
    for i in range(start, end):
        path, check = paths(root, i)
        if (
            path.is_symlink()
            or check.is_symlink()
            or path.stat().st_size != size(report["jobs"][i])
            or check.stat().st_size > 1000
        ):
            raise ValueError("Unexpected grid or direct check")
        rows.append(dict(site=i, grid=digest(path), direct=digest(check)))
    return rows
