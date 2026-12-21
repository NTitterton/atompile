"""Does a statically selected sleeve keep a warm shaft rotating under lateral load?"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest

from . import dynamics, geometry, lammps
from .catalog import TEST
from .posttrain import arena
from .synthesis.outcomes import paired, resample

VERSION = "spin-transfer-v1"
SOURCES = ("pretrained", "supervised", "self_play", "editor", "self_play_revised")
MEASURES = (
    "tail_momentum_ratio",
    "effective_turns",
    "max_offset_angstrom",
    "max_axial_drift_angstrom",
    "max_final_bond_angstrom",
    "energy_range_mev_per_atom",
)


def read(path):
    return json.loads(path.read_bytes())


def validate_settings(cfg):
    if (
        cfg["version"] != VERSION
        or cfg["load_nn"] != dynamics.LOAD_NN
        or cfg["dt_ps"] != dynamics.DT_PS
        or cfg["sample_every"] != dynamics.STRIDE
        or cfg["omega_rad_ps"] != dynamics.OMEGA
        or cfg["steps"] != 64000
        or cfg["warmup_steps"] != 4000
        or cfg["temperature_k"] != 300
        or len(set(cfg["seeds"])) != 3
        or len(cfg["seeds"]) != 3
        or cfg["draws"] != 4096
    ):
        raise ValueError("Changed spin protocol")


def select(rows):
    choices = defaultdict(list)
    for r in rows:
        b = arena.decode(r)
        if r.task != "bearing" or r.group != "shaft/" + b.shaft or r.split != "test":
            raise ValueError("Mixed spin inputs")
        choices[b.shaft].append((abs(b.load_tenths - round(10 * dynamics.LOAD_NN)), r.id, r))
    if set(choices) != set(TEST) or any(
        len(v) != 64 or len({t[1] for t in v}) != 64 for v in choices.values()
    ):
        raise ValueError("Expected the 512 original held-out bearing questions")
    return [min(v)[2] for _, v in sorted(choices.items())]


def choices(r, proposals):
    b = arena.decode(r)
    game = b.payoffs()
    if game.actions != r.actions or game.teacher != r.answer:
        raise ValueError("Changed bearing measurements")
    if any(
        len(set(v)) != 5 or len(v) != 5 or not set(v) <= set(r.actions) for v in proposals.values()
    ):
        raise ValueError("Invalid recorded bearing ranking")
    seq = dict(
        rule=[game.actions[game.baseline]],
        pretrained=proposals["pretrained"][:1],
        supervised=proposals["supervised"][:1],
        self_play=proposals["self_play"][:1],
        self_play_5=proposals["self_play"],
        editor_5=proposals["editor"],
        revised_5=proposals["self_play_revised"],
        screen=game.actions,
    )
    if seq["revised_5"][:1] != seq["self_play"]:
        raise ValueError("Different openings for revised placement")
    scores = dict(zip(game.actions, game.robust.tolist(), strict=True))
    result = {}
    for label, moves in seq.items():
        action = max(moves, key=scores.__getitem__)
        result[label] = dict(
            move=action,
            design=b.physical(action)["bearing"],
            static_score=scores[action],
            static_pass=bool(game.feasible[game.actions.index(action)].all()),
        )
    return dict(id=r.id, request=json.loads(r.details), selected=result)


def prepare(cfg):
    validate_settings(cfg)
    source = Path(".local/trial/bearing/test.parquet")
    run = Path("runs/continuation/gpt-oss")
    parent = run / "test/result.json"
    report = read(parent)
    revision = read(Path("reports/revision-test.json"))
    if (
        digest(parent) != revision["sources"]["baseline"]
        or report["selection"] != read(run / "locked.json")
        or digest(run / "locked.json") != revision["sources"]["language"]
        or digest(Path("runs/editor/locked.json")) != revision["sources"]["editor"]
        or digest(source) != read(source.with_suffix(".json"))["sha256"]
        or digest(source) not in {r["recipe"]["input_sha256"] for r in report["test_files"]}
    ):
        raise ValueError("Inconsistent selection and input receipts")
    rows = list(examples([source]))
    proposals = {}
    hashes = {}
    for name in SOURCES:
        path = Path("runs/editor/test") / (name + ".json")
        if digest(path) != revision["policies"][name]["actions_sha256"]:
            raise ValueError("Changed recorded proposals")
        hashes[name] = digest(path)
        bearing = [r for r in read(path) if r["task"] == "bearing"]
        lookup = {r["id"]: r["actions"] for r in bearing}
        if len(lookup) != len(bearing) or lookup.keys() != {r.id for r in rows}:
            raise ValueError("Incomplete bearing decisions")
        if name in SOURCES[:3]:
            path = parent.parent / (name + ".json")
            if digest(path) != report["results"][name]["predictions_sha256"] or lookup != {
                r["id"]: r["moves"] for r in read(path) if r["task"] == "bearing"
            }:
                raise ValueError("Changed decoder rankings")
        proposals[name] = lookup
    panel = [choices(r, {k: values[r.id] for k, values in proposals.items()}) for r in select(rows)]
    if any(list(r["selected"]) != cfg["policies"] for r in panel):
        raise ValueError("Different policy set")
    return dict(
        settings=cfg,
        requests=panel,
        questions=digest(source),
        test=digest(parent),
        action_hashes=hashes,
        source={m.__name__: digest(Path(m.__file__)) for m in (lammps, geometry, dynamics, arena)},
        potential=lammps.POTENTIAL_SHA256,
    )


def cases(plan):
    result = defaultdict(list)
    for item in plan["requests"]:
        for k, r in item["selected"].items():
            for seed in plan["settings"]["seeds"]:
                result[r["design"], seed].append(k)
    return dict(sorted(result.items()))


def script_id(b, cfg, seed):
    text = dynamics.spin_script(b, cfg["temperature_k"], seed, cfg["warmup_steps"], cfg["steps"])
    return hashlib.sha256(text.encode()).hexdigest()


def metrics(item, b, cfg, seed):
    t, e, com, lz, inertia, xyz = (
        np.asarray(item[k], float)
        for k in (
            "time_ps",
            "total_energy_ev",
            "shaft_center_angstrom",
            "lz_amu_a2_per_ps",
            "izz_amu_a2",
            "final_xyz_angstrom",
        )
    )
    n = cfg["steps"] // cfg["sample_every"] + 1
    size = b.shaft.size + b.sleeve.size
    if (
        item["id"] != b.key
        or item["seed"] != seed
        or seed not in cfg["seeds"]
        or item["load_nn"] != cfg["load_nn"]
        or item["temperature_k"] != cfg["temperature_k"]
        or any(a.shape != (n,) for a in (t, e, lz, inertia))
        or com.shape != (n, 3)
        or xyz.shape != (size, 3)
        or not all(np.isfinite(a).all() for a in (t, e, com, lz, inertia, xyz))
        or np.any(inertia <= 0)
        or not np.isclose(lz[0] / inertia[0], cfg["omega_rad_ps"], atol=1e-7)
        or not np.array_equal(t, np.arange(n) * cfg["sample_every"] * cfg["dt_ps"])
    ):
        raise ValueError("Invalid spin trace or initial state")
    first, second = b.parts()
    edges = np.vstack([geometry.bonds(first), geometry.bonds(second) + b.shaft.size])
    lengths = np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1)
    stats = dict(
        tail_momentum_ratio=float((lz[-(n // 4) :] / lz[0]).mean()),
        max_offset_angstrom=float(np.linalg.norm(com[:, :2], axis=1).max()),
        max_axial_drift_angstrom=float(abs(com[:, 2] - com[0, 2]).max()),
        max_final_bond_angstrom=float(lengths.max()),
        energy_range_mev_per_atom=float(np.ptp(e) * 1000 / size),
    )
    if any(not np.isclose(v, item[k], atol=1e-10, rtol=1e-10) for k, v in stats.items()):
        raise ValueError("Inconsistent independent trace diagnostics")
    omega = lz / inertia
    stats["effective_turns"] = float(np.sum(np.diff(t) * (omega[1:] + omega[:-1])) / (4 * np.pi))
    return stats


class LongSpin(lammps.Simulator):
    """Allow a fourfold extension study on a shared CPU core."""

    def run(self, directory, script, timeout=900):
        return super().run(directory, script, timeout=max(timeout, 7200))


def simulate(root, plan, workers, *, interval=None):
    validate_settings(plan["settings"])
    return simulate_panel(root, plan, workers, interval=interval)


def simulate_panel(root, plan, workers, *, interval=None):
    """Measure or verify a previously checked flexible bearing protocol."""
    cfg = plan["settings"]
    folder = root / "trajectories"
    recipe = root / "plan.json"
    if workers:
        folder.mkdir(parents=True, exist_ok=True)
        if not recipe.exists():
            atomic_json(recipe, plan)
    if plan != read(recipe):
        raise ValueError("Inconsistent placement plan")
    sha = digest(recipe)
    sim = LongSpin.local() if workers else None
    binary = digest(sim.binary) if sim else None

    def one(key):
        label, seed = key
        b = geometry.Bearing.parse(label)
        script = script_id(b, cfg, seed)
        dest = folder / f"{label}-{seed}.json"
        if workers and not dest.exists():
            print("Running", label, seed, flush=True)
            trace = dynamics.spin(
                sim, b, cfg["temperature_k"], seed, warmup=cfg["warmup_steps"], steps=cfg["steps"]
            )
            metrics(trace, b, cfg, seed)
            atomic_json(dest, dict(binary=binary, plan=sha, input_sha256=script, trace=trace))
        info = read(dest)
        if (
            info["plan"] != sha
            or info["input_sha256"] != script
            or binary
            and info["binary"] != binary
        ):
            raise ValueError("Wrong trajectory recipe")
        values = metrics(info["trace"], b, cfg, seed)
        return dict(**info, metrics=values, sha256=digest(dest))

    jobs = cases(plan)
    if interval is not None:
        start, stop = interval
        if not workers or not 0 <= start < stop <= len(jobs):
            raise ValueError("Supply a nonempty interval of simulation indices")
        jobs = tuple(jobs)[start:stop]
    if workers:
        print(len(jobs), "distinct runs", sha, flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for j, _ in enumerate(pool.map(one, jobs), 1):
                if j % 5 == 0 or j == len(jobs):
                    print(j, "of", len(jobs), "verified", flush=True)
        return None if interval is not None else simulate_panel(root, plan, 0)
    results = {key: one(key) for key in jobs}
    if len({x["binary"] for x in results.values()}) != 1:
        raise ValueError("Multiple builds in one panel")
    return results


def summarize(plan, results):
    cfg = plan["settings"]
    selected = plan["requests"]
    if set(results) != cases(plan).keys():
        raise ValueError("Different candidate panel")
    by_shaft = {}
    arms = {}
    series = {}
    for name in cfg["policies"]:
        data = []
        for r in selected:
            shaft = r["request"]["shaft"]
            b = r["selected"][name]["design"]
            grouped = [results[b, seed]["metrics"] for seed in cfg["seeds"]]
            values = {k: float(np.mean([s[k] for s in grouped])) for k in MEASURES}
            by_shaft.setdefault(shaft, {})[name] = dict(**r["selected"][name], **values)
            data.append(values)
        series[name] = {k: [x[k] for x in data] for k in MEASURES}
        arms[name] = {k: float(np.mean(v)) for k, v in series[name].items()}
    draws = resample(["shaft"] * len(selected), draws=cfg["draws"], label=VERSION)
    compared = {
        lhs + "_vs_" + rhs: {k: paired(series[lhs][k], series[rhs][k], draws) for k in MEASURES}
        for lhs, rhs in cfg["contrasts"]
    }
    return dict(
        trials=len(results),
        build=next(iter(results.values()))["binary"],
        plan=next(iter(results.values()))["plan"],
        settings=cfg,
        policies=arms,
        shafts=by_shaft,
        contrasts=compared,
        measurements=[
            dict(id=b, seed=s, sha256=x["sha256"], input_sha256=x["input_sha256"], **x["metrics"])
            for (b, s), x in sorted(results.items())
        ],
    )
