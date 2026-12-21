"""Edit the teeth of a fixed installation. Inspect the full cycle only after selection."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm import replay
from nanollm.posttrain.arena import GEAR_ACTIONS
from nanollm.posttrain.moving_arena import MovingBrief

from . import dynamics, exchange, parts, retrofit, retrofit_policy, tandem, transfer

VERSION = "installed-pair-v1"
PLAN = Path("configs/transfer.json")


def request(doc):
    """One existing moving-gear grid, with a fixed three-digit mounting action."""
    keys = {"version", "brief", "action"}
    if (
        not isinstance(doc, dict)
        or set(doc) not in (keys, keys | {"id"})
        or doc["version"] != VERSION
        or doc["action"] not in GEAR_ACTIONS
        or not isinstance(doc["brief"], dict)
        or doc["brief"].get("mesh") not in retrofit.MESHES
    ):
        raise ValueError("Expected an installed S8-H16, H16-S16 or S16-S32 pair")
    try:
        brief = MovingBrief(**doc["brief"])
    except TypeError as exc:
        raise ValueError("Invalid drive brief") from exc
    if (
        any(
            type(value) is not (str if key in ("goal", "mesh", "trial") else int)
            for key, value in asdict(brief).items()
        )
        or not 3 <= brief.support <= 24
    ):
        raise ValueError("Use integer drive parameters and 3–24 nN support")
    name = doc.get("id", replay.fingerprint(asdict(brief)))
    if not isinstance(name, str) or not 1 <= len(name) <= 128:
        raise ValueError("Expected a short installation id")
    return dict(version=VERSION, id=name, brief=asdict(brief), action=doc["action"]), brief


def offers(source, intact, predict=None):
    row, spec = request(source["request"])
    if source["mode"] == "fixed":
        if source["budget"] != 1 or predict is not None:
            raise ValueError("A fixed edit has exactly one candidate")
        retrofit.mesh(spec.mesh, source["fixed"])
        return [source["fixed"]]
    if (
        source["mode"] not in ("assembly", "incumbent")
        or predict is None
        or not 1 <= source["budget"] <= 8
        or source["mode"] == "incumbent"
        and source["budget"] != 4
    ):
        raise ValueError("Expected 1 to 8 ranked edits")
    req, text, choices = retrofit_policy.observation(
        row, row["action"], next(iter(intact.values()))
    )
    menus = replay.groups(choices)
    fields = predict(req, text, menus).validate(text, menus)
    if source["mode"] == "incumbent":
        return [list(retrofit.STOCK), *additional(fields, choices)]
    return retrofit_policy.top_edits(fields, choices, source["budget"])


def additional(fields, choices):
    """Add the three most likely changed pairs to an already measured intact machine."""
    top = retrofit_policy.top_edits(fields, choices, 4)
    return [pair for pair in top if tuple(pair) != retrofit.STOCK][:3]


def select(ranked, trials):
    if ranked != [trial["cuts"] for trial in trials]:
        raise ValueError("Different ordered proposals")
    scores = [transfer.scores(list(trial["cases"].values())) for trial in trials]
    winner = max(range(len(scores)), key=lambda i: scores[i]["robust"])
    return dict(rank=winner + 1, cuts=ranked[winner], short_scores=scores)


def describe(folder):
    report = transfer.read(folder / "pair.json")
    src = report["source"]
    trials = transfer.read(folder / "trials.json")
    cycles = trials["cycles"]
    return dict(
        mesh=src["request"]["brief"]["mesh"],
        placement=report["placement"],
        atoms=report["composition"]["atoms"],
        cuts=src["selected"]["cuts"],
        rank=src["selected"]["rank"],
        proposals=src["budget"],
        passed=sum(x["admissible"] for k, x in cycles.items() if k != "half_step"),
        conditions=len(cycles) - 1,
        cases={
            k: {
                key: v.get(key)
                for key in ("status", "admissible", "peak_reaction_nn", "delivery_fraction")
            }
            for k, v in cycles.items()
        },
    )


def run(args, *, incumbent=None, designer=None):
    if args.dest.exists():
        raise FileExistsError("Choose a fresh installation directory")
    row, spec = request(transfer.read(args.request))
    action = row["action"]
    manual = args.cuts is not None
    if not 1 <= args.workers <= 8 or (
        args.budget is not None and not 1 <= args.budget <= (1 if manual else 8)
    ):
        raise ValueError("Use 1–8 workers, 1–8 model proposals or a single fixed edit")
    if manual:
        retrofit.mesh(spec.mesh, args.cuts)
    source = dict(
        study=VERSION,
        request=row,
        mode="fixed" if manual else "assembly" if incumbent is None else "incumbent",
        fixed=args.cuts,
        budget=args.budget or (1 if manual else 8),
        config_sha256=digest(PLAN),
        cad=digest(parts.REFERENCE),
    )
    plan = dict(config=transfer.read(PLAN))
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.dest.parent) as tmp:
        folder = Path(tmp) / "design"
        recording = Path(tmp) / "fields.json"

        def predict(req, text, menus):
            if args.recorded is not None:
                recording.write_bytes(args.recorded.read_bytes())
                return replay.Recorded.open(recording, "assembly", req)
            from nanollm.posttrain.inference import Designer

            return replay.record(
                Designer.open(args.adapter, assembly=True) if designer is None else designer,
                "assembly",
                req,
                text,
                menus,
                args.adapter / "assembly.json",
                recording,
            )

        intact = retrofit.simulate({}, row, action, retrofit.STOCK, True, existing=incumbent)
        ranked = offers(source, intact, None if manual else predict)

        def screen(cuts):
            cases = (
                intact
                if tuple(cuts) == retrofit.STOCK
                else retrofit.simulate({}, row, action, tuple(cuts), True)
            )
            return dict(cuts=cuts, cases=cases)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            short = list(pool.map(screen, ranked))
        selection = select(ranked, short)
        cuts = selection["cuts"]
        cycles = retrofit.simulate(plan, dict(row, slot=0), action, tuple(cuts), False)
        trials = Path(tmp) / "trials.json"
        atomic_json(trials, dict(reference=intact, proposals=short, cycles=cycles))
        source.update(
            selected=selection,
            trials_sha256=digest(trials),
            fields_sha256=None if manual else digest(recording),
        )
        mount = retrofit.fixed_mount(spec, action)
        a, b = spec.mesh.split("-")
        exchange.package(
            folder,
            retrofit.variants(a)[cuts[0]],
            retrofit.variants(b)[cuts[1]],
            mount,
            spec,
            dt=plan["config"]["dt_ps"],
            provenance=source,
        )
        trials.rename(folder / trials.name)
        if not manual:
            recording.rename(folder / recording.name)
        check(folder)
        if args.dest.exists():
            raise FileExistsError(args.dest)
        folder.rename(args.dest)
    return describe(args.dest)


def check(folder):
    """Verify rankings and work ledgers, reconstruct the installed CAD and check the trace."""
    report = transfer.read(folder / "pair.json")
    source = report["source"]
    row, duty = request(source["request"])
    action = row["action"]
    path = folder / "trials.json"
    recording = folder / "fields.json"
    manual = source["mode"] == "fixed"
    if (
        source["study"] != VERSION
        or source["request"] != row
        or source["config_sha256"] != digest(PLAN)
        or source["cad"] != digest(parts.REFERENCE)
        or source["trials_sha256"] != digest(path)
        or recording.exists() == manual
        or source["fields_sha256"] != (None if manual else digest(recording))
        or (source["fixed"] is not None) != manual
    ):
        raise ValueError("Changed installation inputs or trials")
    data = transfer.read(path)
    reference = retrofit.simulate({}, row, action, retrofit.STOCK, True, existing=data["reference"])

    def predict(req, text, menus):
        return replay.Recorded.open(recording, "assembly", req)

    ranked = offers(source, reference, None if manual else predict)
    selected = select(ranked, data["proposals"])
    if source["selected"] != selected:
        raise ValueError("Different short-screen winner")
    for trial in data["proposals"]:
        edits = tuple(trial["cuts"])
        retrofit.simulate({}, row, action, edits, True, existing=trial["cases"])
        if edits == retrofit.STOCK and trial["cases"] != reference:
            raise ValueError("The intact proposal differs from the reference")
    cuts = tuple(selected["cuts"])
    plan = dict(config=transfer.read(PLAN))
    cycles = retrofit.simulate(
        plan, dict(row, slot=0), action, cuts, False, existing=data["cycles"]
    )
    pair = retrofit.mesh(duty.mesh, cuts)
    mount = retrofit.fixed_mount(duty, action)
    expected = dict(
        load_pn_nm=duty.load,
        pitch_ps=duty.pitch,
        goal=duty.goal,
        support_nn=duty.support,
        pitches=math.lcm(pair.driver.teeth, pair.follower.teeth),
        max_dt_ps=plan["config"]["dt_ps"],
    )
    m = cycles["nominal"]
    seated = m["status"] != "unseated"
    files = {"geometry.npz", "pair.xyz", "pair.mol"}
    if seated:
        files.add("motion.npy")
    if (
        report["version"] != "rotor-pair-v1"
        or set(report["files"]) != files
        or any(report["files"][f] != digest(folder / f) for f in files)
        or report["state"] != ("loaded" if seated else "unseated_registration")
        or report["trajectory_columns"] != (list(dynamics.COLUMNS) if seated else [])
        or report["composition"] != tandem.composition(pair, mount)
        or report["simulation"] != m
        or report["operation"] != expected
        or report["placement"] != asdict(mount)
    ):
        raise ValueError("Unexpected installed pair or nominal result")
    pose = pair.poses(0, mount.clock + m.get("initial_phase_teeth", 0), mount.span, mount.axial)
    if not np.allclose(pose, report["initial_pose_rad_rad_angstrom_angstrom"], rtol=0, atol=1e-12):
        raise ValueError("Different engagement")
    a, b = pair.driver, pair.follower
    n = len(a.atoms)
    with np.load(folder / "geometry.npz", allow_pickle=False) as f:
        if (
            int(f["driver_count"]) != n
            or not np.array_equal(f["atomic_numbers"], np.r_[a.atoms.numbers, b.atoms.numbers])
            or not np.array_equal(f["bonds"], np.vstack((a.bonds, b.bonds + n)))
            or not np.allclose(
                f["body_angstrom"], np.vstack((a.atoms.xyz, b.atoms.xyz)), rtol=0, atol=1e-10
            )
            or not np.allclose(
                f["positions_angstrom"],
                np.vstack([r.xyz for r in pair.place(pose)]),
                rtol=0,
                atol=1e-10,
            )
        ):
            raise ValueError("The coordinates or bonds differ from the installation")
        for role, key, cut, ids in zip(
            ("driver", "follower"),
            duty.mesh.split("-"),
            cuts,
            (slice(n), slice(n, None)),
            strict=True,
        ):
            v = retrofit.variants(key)[cut]
            if (
                report[role] != dict(**v.manifest(), key=v.part.key, teeth=v.part.teeth)
                or not np.array_equal(f[role + "_removed"], v.removed)
                or not np.array_equal(f[role + "_caps"], v.caps)
                or not np.array_equal(
                    f["source_index"][ids], np.r_[v.retained, np.full(len(v.caps), -1)]
                )
            ):
                raise ValueError("Changed surface edit")
    if seated:
        trace = np.load(folder / "motion.npy", mmap_mode="r", allow_pickle=False)
        if (
            trace.shape != (m["steps"] + 1, len(dynamics.COLUMNS))
            or not np.allclose(trace[0, 1:3], pose[:2], rtol=0, atol=1e-12)
            or not np.isfinite(trace).all()
            or trace[-1, 0] != m["elapsed_ps"]
            or trace[:, -1].max() != m["peak_reaction_nn"]
        ):
            raise ValueError("Unexpected nominal trajectory")
    return report, pair, mount
