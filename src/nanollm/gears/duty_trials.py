"""Common unbroken driver cycles on frozen S8–S16 design programs."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.synthesis import space

from . import duty, panel, parts, speed, tandem

PLAN = Path("configs/duty.json")
PRIOR = Path("reports/speed.json")
REQUEST = Path("examples/briefs/assembly.json")
ROOT = Path("runs/load-steps")
PORTABLE = Path("artifacts/examples")
PROFILES = ("steady", "light_first", "heavy_first")


def read(path):
    return json.loads(path.read_bytes())


def settings():
    cfg = read(PLAN)
    if (
        cfg["version"] != "load-steps-v1"
        or digest(PRIOR) != cfg["reference_sha256"]
        or digest(REQUEST) != cfg["request_sha256"]
        or set(cfg["loads"]) != set(PROFILES)
        or any(
            len(v) != 4 or sum(v) != 3600 or v[0] != 900 or v[-1] != 900
            for v in cfg["loads"].values()
        )
        or cfg["loads"]["steady"] != [900] * 4
        or cfg["loads"]["light_first"] != cfg["loads"]["heavy_first"][::-1]
        or not 1 <= cfg["refine_per_group"] < 8
    ):
        raise ValueError("Changed load study")
    return cfg


def cases(cfg):
    """Vary the installation once and keep both load order and resolution paired."""
    rng = np.random.default_rng(cfg["seed"])
    variation = cfg["variation"]
    for group, (pitch, sign) in enumerate(product(cfg["pitch_ps"], cfg["signs"])):
        starts = rng.permutation(8)
        for j, k in enumerate(starts):
            x, y, z = rng.uniform(-1.0, 1.0, 3)
            yield dict(
                case=group * 8 + int(k) + 1,
                group=group,
                pitch_ps=pitch,
                sign=sign,
                start=int(k),
                span_delta=round(float(variation["span"] * x), 6),
                axial_delta=round(float(variation["axial"] * y), 6),
                scale=round(float(1 + variation["scale"] * z), 6),
                refine=j < cfg["refine_per_group"],
            )


def schedule(cfg, case, resolution, profile):
    if resolution == "refine" and not case["refine"]:
        raise ValueError("Outside the matched refinement sample")
    return duty.Duty(
        tuple(case["sign"] * k for k in cfg["loads"][profile]),
        case["pitch_ps"],
        dt_ps=cfg["dt_ps"][resolution],
        support_nn=cfg["support_nn"],
        **{k: case[k] for k in ("start", "span_delta", "axial_delta", "scale")},
    )


def source(cfg, name, arena, folder):
    if name in cfg["beam"]:
        a, b, *placement = read(PRIOR)["choices"][name]
        system = parts.Mesh(arena.a[a].part, arena.b[b].part)
        mount = tandem.Mount(*placement)
        meta = dict(source="beam", program=[a, b, *placement], report=cfg["reference_sha256"])
    else:
        spec = cfg["programs"][name]
        root = folder / spec["folder"]
        report, system, mount, _ = panel.open_pair(root)
        origin = report["source"]
        target = read(REQUEST)
        code = origin["program"]
        if (
            origin["request"] != target
            or origin["selection"] != spec["selection"]
            or origin["codes"] != space.program_codes(code)
            or (origin["adapter_sha256"] is None) != (name == "uniform_search")
            or (
                "seed" in spec
                and (
                    origin["seed"] != spec["seed"]
                    or origin["trials"] != spec["trials"]
                    or origin["rounds"] != 4
                    or not origin["full_cycle_selection"]
                )
            )
            or ("seed" not in spec and len(origin["attempts"]) != spec["trials"])
        ):
            raise ValueError("Different assembly or search budget")
        reference, ref_mount = arena.build(space.Request.read(target).window, code)
        if ref_mount != mount:
            raise ValueError("Other assembly mount")
        for x, y in [(system.driver, reference.driver), (system.follower, reference.follower)]:
            if (
                not np.array_equal(x.atoms.numbers, y.atoms.numbers)
                or not np.allclose(x.atoms.xyz, y.atoms.xyz, rtol=0, atol=1e-8)
                or not np.array_equal(x.bonds, y.bonds)
            ):
                raise ValueError("Mismatch with assembly program")
        meta = dict(
            source="standalone",
            program=code,
            pair_sha256=digest(root / "pair.json"),
            geometry_sha256=report["files"]["geometry.npz"],
            adapter=origin["adapter_sha256"],
        )
    if (system.driver.teeth, system.follower.teeth) != (8, 16):
        raise ValueError("Expected transmission 8 to 16")
    meta.update(mount=asdict(mount), atoms=len(system.driver.atoms) + len(system.follower.atoms))
    return system, mount, meta


def recipe():
    files = (
        "duty.py",
        "duty_trials.py",
        "kinetic.py",
        "tandem.py",
        "beam.py",
        "carve.py",
        "parts.py",
        "dynamics.py",
        "trajectory.c",
        "contact.c",
        "_trajectory.so",
        "_contact.so",
    )
    cfg = settings()
    return dict(
        plan=cfg,
        code={f: digest(Path(__file__).with_name(f)) for f in files},
        cad=digest(parts.REFERENCE),
        cases=list(cases(cfg)),
    )


def check_group(cfg, case, resolution, results):
    if set(results) != set(PROFILES):
        raise ValueError("Expected three matched profiles")
    steady = results["steady"]
    for name, row in results.items():
        plan = asdict(schedule(cfg, case, resolution, name))
        plan["loads"] = list(plan["loads"])
        if row["schedule"] != plan:
            raise ValueError("Other perturbation or load")
        if row["blocks"][:1] != steady["blocks"][:1]:
            raise ValueError("Different first revolution at identical load")
        if row["status"] == "unseated":
            if row != steady | {"schedule": plan}:
                raise ValueError("Inconsistent engagement")
        elif row["blocks"][0]["status"] != "completed" and row != steady | {"schedule": plan}:
            raise ValueError("Unexpected difference before load change")


def lock(path, data, verify):
    if not path.exists() and not verify:
        atomic_json(path, data)
    if read(path) != data:
        raise ValueError(f"Changed study inputs in {path}")
    return digest(path)


def run(dest, source_dir, names, workers, verify):
    identity = recipe()
    cfg = identity["plan"]
    available = [*cfg["beam"], *cfg["programs"]]
    names = names or available
    if not 1 <= workers <= 12 or len(names) != len(set(names)) or set(names) - set(available):
        raise ValueError("Invalid study parameters")
    common = lock(dest / "study.json", identity, verify)
    beam = (
        speed.FullArena(read(Path("configs/speed.json"))) if set(names) & set(cfg["beam"]) else None
    )
    domain = space.Domain() if set(names) & cfg["programs"].keys() else None
    systems = {}
    for name in names:
        mesh, mount, meta = source(cfg, name, beam if name in cfg["beam"] else domain, source_dir)
        signature = lock(
            dest / name / "design.json", dict(study=common, design=name, choice=meta), verify
        )
        systems[name] = mesh, mount, signature
    jobs = [
        (n, c, r)
        for n in names
        for c in identity["cases"]
        for r in ("regular", "refine")
        if r == "regular" or c["refine"]
    ]

    def compare(entry):
        name, case, resolution = entry
        mesh, mount, selection = systems[name]
        path = dest / name / f"{resolution}-{case['case']:02d}.json"
        args = dict(selection=selection, case=case, resolution=resolution)
        if not path.exists() and not verify:
            trials = {}
            for profile in PROFILES:
                plan = schedule(cfg, case, resolution, profile)
                trials[profile], _ = duty.run(mesh, mount, plan)
            check_group(cfg, case, resolution, trials)
            atomic_json(path, dict(inputs=args, trials=trials))
        data = read(path)
        if data["inputs"] != args:
            raise ValueError("Mismatched duty receipt")
        check_group(cfg, case, resolution, data["trials"])
        return name, case["case"], resolution, data["trials"]

    records = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, (name, i, resolution, measures) in enumerate(pool.map(compare, jobs), 1):
            records[name, i, resolution] = measures
            if j == 1 or j % 10 == 0 or j == len(jobs):
                print(j, "of", len(jobs), "matched installations", name, resolution, flush=True)
    return identity, records
