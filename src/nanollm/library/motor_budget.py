"""Test the deployed motor ranking and screening rules on fresh two-cycle challenges."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile import coupled as accounting
from atompile.fetch import digest
from nanollm.gears import duty, parts, tournament
from nanollm.gears.tournament import fingerprint, save
from nanollm.synthesis import space
from nanollm.transmission import coupled

from . import lookup, motor_deploy, motor_score, physical, powered, ranking

PLAN = Path("configs/motor-budget.json")
LOCK = "a9445dec08b486827cd096b78c779a6c10f570884c71f2aff85fca1c8b838d60"
ROOT = Path("runs/motor-budget")
SEAL = Path("reports/motor-budget-choices.json")
REPORT = Path("reports/motor-budget.json")
PREDICTIONS = powered.ROOT / "predictions.json"
RANKS = ("league", "supervised", "lookup", "random")
read = physical.read


def plan():
    if digest(PLAN) != LOCK:
        raise ValueError("Changed motor screening protocol")
    return read(PLAN)


def challenge(p, req, i):
    """Vary duty, keeping the same perturbation to all mounts at this installation."""
    cfg = p["window"]
    rng = np.random.default_rng([p["seed"], i, 1])

    def delta(field):
        return round(float(rng.uniform(-cfg[field], cfg[field])), 6)

    a, b = (int(s[1:]) for s in req.window.pair.split("-"))
    mount = dict(
        span_delta=delta("span_error"),
        axial_delta=delta("axial_error"),
        scale=1 + delta("contact_error"),
        start=int(rng.integers(a)),
    )
    q = p["test"]
    cases = [
        mount,
        dict(mount, load_pn_nm=req.load * q["overload"], pitch_ps=req.pitch * q["faster_pitch"]),
        dict(mount, cold=True),
        dict(mount, cold=True, load_pn_nm=-req.load),
    ]
    return dict(pitches=q["cycles"] * math.lcm(a, b), dt=q["dt"], conditions=cases)


def scheduled(p, item, phase, actions=None):
    if phase == "screen":
        indices = {item["fixed"]}
        for order in item["ranks"].values():
            indices.update(order[: p["screen"]["budget"]])
        return sorted(indices), dict(
            pitches=p["screen"]["pitches"], dt=p["screen"]["dt"], conditions=[{}]
        )
    if phase not in ("test", "refine") or actions is None:
        raise ValueError("Unknown phase or missing sealed choices")
    i = item["index"]
    job = challenge(p, space.Request.read(item["request"]), i)
    if phase == "refine":
        refine = p["refine"]
        if i % refine["stride"] != refine["slot"]:
            return [], job
        job["dt"] = refine["dt"]
    return sorted(set(actions.values())), job


def menus_for(pair, sizes):
    a, b = pair.split("-")

    def cuts(key):
        return tuple(sorted(j for k, j in sizes if k == key))

    return (
        cuts(a),
        cuts(b),
        tuple(range(len(space.SPACING))),
        tuple(range(len(space.AXIAL))),
        tuple(range(int(b[1:]))),
    )


def inputs(p, sizes, predictions=PREDICTIONS):
    if digest(predictions) != p["predictions_sha256"]:
        raise ValueError("Mismatched motor predictions")
    seal = read(predictions)
    nn = lookup.Lookup(powered=True)
    if (
        nn.digest != p["lookup_sha256"]
        or fingerprint(nn.archive) != seal["choice"]["archive"]
        or seal["choice"]["recommended"] != "self_play"
    ):
        raise ValueError("Different action archive, neighbor model or checkpoint")
    prior = read(Path("reports/motor-fit/neighbors.json"))["actions"]
    reqs = physical.operating_tests(read(physical.PLAN), read(physical.PREVIOUS))
    rows = []
    for i, (req, choice, fields, match) in enumerate(
        zip(reqs, seal["decisions"], seal["fields"], prior, strict=True)
    ):
        programs = physical.programs(req.window, nn.archive)
        menus = menus_for(req.window.pair, sizes)
        if (
            choice["index"] != i
            or choice["request"] != req.record()
            or choice["programs"] != programs
        ):
            raise ValueError("Mismatched program list or question")
        ranks = {}
        for name, key in (("league", "self_play"), ("supervised", "supervised")):
            scores = ranking.distribution(menus, fields[key], programs)
            ranks[name] = [
                r["library_index"]
                for r in sorted(scores, key=lambda v: -v["library_log_probability"])
            ]
            if ranks[name][0] != choice["actions"][key]:
                raise ValueError("Different top program")
        control = nn.rank(req)
        ranks["lookup"] = [r["library_index"] for r in control["ranked"]]
        if (
            ranks["lookup"][0] != match["motor_lookup"]
            or control["neighbor_ids"] != match["neighbors"]
        ):
            raise ValueError("Different torque neighbors")
        ranks["random"] = np.random.default_rng([p["seed"], i, 0]).permutation(16).tolist()
        fixed = seal["constant"][req.window.pair]
        if (
            fixed != choice["actions"]["fixed"]
            or choice["actions"]["powered"] != ranks["league"][0]
            or any(sorted(order) != list(range(16)) for order in ranks.values())
        ):
            raise ValueError("Invalid order or fixed policy")
        rows.append(
            dict(index=i, request=req.record(), programs=programs, ranks=ranks, fixed=fixed)
        )
    if len(rows) != 128:
        raise ValueError("Incomplete operating grid")
    return rows


def select(p, item, short):
    expected, _ = scheduled(p, item, "screen")
    if sorted(short) != expected or any(not math.isfinite(v) or abs(v) > 1 for v in short.values()):
        raise ValueError("Missing or invalid motor screen")
    choices = {"fixed": item["fixed"]}
    for name in RANKS:
        order = item["ranks"][name]
        choices[name + "1"] = order[0]
        choices[name + "4"] = max(order[: p["screen"]["budget"]], key=short.__getitem__)
    return choices


def identity(p, rows):
    """Source identifies the experiment. Compiled binaries identify the host separately."""
    paths = [
        Path(m.__file__)
        for m in (
            lookup,
            motor_deploy,
            motor_score,
            physical,
            powered,
            ranking,
            space,
            duty,
            coupled,
            accounting,
        )
    ]
    paths.extend([Path(__file__), Path(coupled.__file__).with_suffix(".c")])
    root = Path(__file__).resolve().parents[2]
    return dict(
        plan=p,
        rows=fingerprint(rows),
        source={path.resolve().relative_to(root).as_posix(): digest(path) for path in paths},
    )


def environment():
    return dict(
        version=tournament.version(plan()),
        kernel=digest(coupled.LIBRARY),
        reference=digest(parts.REFERENCE),
    )


def trial(p, item, phase, index, job, domain):
    req = space.Request.read(item["request"])
    move = item["programs"][index]
    if phase == "screen":
        return [motor_deploy.screen(domain, req, move)]
    mesh, mount = domain.build(req.window, move)
    return [powered.measure(mesh, mount, req, case, job, p) for case in job["conditions"]]


def check(p, item, sizes, phase, index, job, raw):
    req = space.Request.read(item["request"])
    move = item["programs"][index]
    for result, case in zip(raw, job["conditions"], strict=True):
        motor_score.diagnostics(result, job, req, move, case, p)
        motor_score.check_masses(result, sizes, req.window, move)
        grade = motor_score.grade(result, req)
        if any(result[k] != grade[k] for k in ("admissible", "credit")):
            raise ValueError("Different pass or work credit")
        if phase == "screen" and any(result[k] != v for k, v in grade.items()):
            raise ValueError("Screen differs from motor grading")


def collect(phase, *, workers=0, root=ROOT, predictions=PREDICTIONS, seal=SEAL):
    if (
        phase not in ("screen", "cycles", "check")
        or not 0 <= workers <= 12
        or workers
        and phase == "check"
    ):
        raise ValueError("Invalid phase or worker count")
    p = plan()
    sizes = motor_score.dimensions()
    rows = inputs(p, sizes, predictions)
    spec = identity(p, rows)
    header = root / "recipe.json"
    if workers and phase == "screen":
        save(header, dict(spec, environment=environment()))
    known = read(header)
    if known != dict(spec, environment=known["environment"]) or (
        workers and known["environment"] != environment()
    ):
        raise ValueError("Different source, host or motor inputs")
    stamp = digest(header)
    domain = space.Domain() if workers else None
    if domain and any(
        domain.choices(item["request"]["window"]["pair"])
        != menus_for(item["request"]["window"]["pair"], sizes)
        for item in rows
    ):
        raise ValueError("Part codes differ from the deployed environment")

    choices = []
    panels = {}
    totals = {}
    phases = ["screen"] if phase == "screen" else ["screen", "test", "refine"]
    for kind in phases:
        create = workers and (kind == "screen") == (phase == "screen")
        prefix = None if kind == "screen" else digest(seal)

        def recover(item, mode=kind, new=create, proof=prefix):
            i = item["index"]
            active = None if mode == "screen" else choices[i]["actions"]
            ids, job = scheduled(p, item, mode, active)
            if not ids:
                return
            path = root / mode / f"{i:03}.json"
            params = dict(recipe=stamp, seal=proof, index=i, phase=mode, indices=ids, job=job)
            if new and not path.exists():
                data = [trial(p, item, mode, k, job, domain) for k in ids]
                save(path, dict(params, trials=data, sha256=fingerprint(data)))
            block = read(path)
            data = block["trials"]
            if block != dict(params, trials=data, sha256=fingerprint(data)):
                raise ValueError(f"Different trial or sealed program at {path}")
            for k, raw in zip(ids, data, strict=True):
                check(p, item, sizes, mode, k, job, raw)
            return i, dict(zip(ids, data, strict=True)), digest(path)

        cases = {}
        hashes = {}
        runs = steps = 0
        with ThreadPoolExecutor(max(1, workers)) as pool:
            for block in pool.map(recover, rows):
                if block is None:
                    continue
                i, data, sha = block
                cases[i] = data
                hashes[str(i)] = sha
                for seq in data.values():
                    runs += len(seq)
                    steps += sum(t["steps"] for t in seq)
                if kind == "screen":
                    scores = {k: v[0]["utility"] for k, v in data.items()}
                    choices.append(dict(index=i, actions=select(p, rows[i], scores), trial=sha))
                if len(cases) % 16 == 0:
                    print(kind, len(cases), "requests", runs, "trials", steps, "steps", flush=True)
        panels[kind] = cases
        totals[kind] = dict(
            requests=len(cases), trials=runs, steps=steps, receipts=fingerprint(hashes)
        )
        if kind == "screen":
            record = dict(version=p["version"], recipe=stamp, decisions=choices)
            if create:
                save(seal, record)
            if read(seal) != record:
                raise ValueError("Changed decision before longer measurement")
    return dict(plan=p, rows=rows, panels=panels, choices=choices, totals=totals, seal=digest(seal))
