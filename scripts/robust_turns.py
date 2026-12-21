"""Compare two teachers on complete cycles for all solvable v1 training drives."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import kinetic, tandem, transfer
from nanollm.gears.bank import GEARS
from nanollm.gears.mount_report import verify_trial
from nanollm.gears.parts import Mesh
from nanollm.gears.surface import AXIAL, CLOCKS, Grid
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import MovingBrief

CFG = Path(__file__).resolve().parents[1] / "configs/robust.json"
REFERENCE = "data/cad/reference/reference.parquet"


@dataclass(frozen=True)
class Setup:
    mesh: str
    span: float
    axial: float
    clock: int
    pitch: float
    load: float
    cold: bool
    scale: float
    pitches: int
    dt: float

    @property
    def token(self):
        return fingerprint(asdict(self))

    def mode(self):
        return dict(pitches=self.pitches, dt=self.dt)

    def trial(self):
        return dict(
            load_pn_nm=self.load, pitch_ps=self.pitch, start=0, cold=self.cold, scale=self.scale
        )

    def move(self):
        return [0, 0, self.span, self.axial, self.clock]


def placement(grid, brief, code):
    i, j, k = brief.point(code)
    return float(grid.span[i]), float(AXIAL[j]), int(CLOCKS[k])


def conditions(grid, brief, code, cfg):
    span, axial, clock = placement(grid, brief, code)
    mesh = grid.mesh
    length = math.lcm(mesh.driver.teeth, mesh.follower.teeth)
    if grid.mesh.key != brief.mesh or brief.mesh not in GEARS["train"]:
        raise ValueError("Unexpected mesh")
    yield (
        "short",
        "nominal",
        Setup(
            brief.mesh,
            span,
            axial,
            clock,
            float(brief.pitch),
            float(brief.load),
            False,
            1.0,
            2,
            0.02,
        ),
    )
    for phase, dt in zip(("primary", "refined"), cfg["dt_ps"], strict=True):
        for name, c in cfg["cases"].items():
            yield (
                phase,
                name,
                Setup(
                    brief.mesh,
                    span + c.get("span_delta", 0.0),
                    axial + c.get("axial_delta", 0.0),
                    clock,
                    float(c.get("pitch_ps", brief.pitch)),
                    float(brief.load * c.get("load_multiplier", 1.0)),
                    c.get("cold", False),
                    c.get("scale", 1.0),
                    length,
                    dt,
                ),
            )


def jobs(labels, parts, cfg):
    receipt = referenced(labels.root, labels.files, "provenance/labels.json")
    note = json.loads(receipt.read_bytes())
    if (
        note["parent"] != parts.sha256
        or note["inputs"][REFERENCE] != parts.files[REFERENCE]["sha256"]
    ):
        raise ValueError("Different reference")
    ref = referenced(parts.root, parts.files, REFERENCE)
    columns = [
        "task",
        "id",
        "group",
        "details",
        "legal_codes",
        "conditions",
        "nominal_target",
        "robust_target",
        "nominal_column",
        "pass_masks",
    ]
    grids = {}
    requests = {}
    tasks = {}
    first = {}
    counts = Counter()
    for b in labels.batches("grids", "train", columns=columns):
        for r in b.to_pylist():
            if r["task"] != "drive" or r["robust_target"] is None:
                continue
            i = r["id"]
            brief = MovingBrief(**json.loads(r["details"]))
            mesh = brief.mesh
            if mesh not in grids:
                grids[mesh] = Grid(Mesh.parse(mesh, ref), 0)
            if i in requests or r["conditions"] != 36 or len(r["legal_codes"]) != 75:
                raise ValueError("Changed drive grid")
            counts[mesh] += 1
            solutions = {}
            for arm in cfg["contrast"]:
                code = r[arm]
                mask = r["pass_masks"][r["legal_codes"].index(code)]
                if not mask & (1 << r["nominal_column"]) or (
                    arm == "robust_target" and mask.bit_count() != 36
                ):
                    raise ValueError("Missing nominal or all-condition success")
                refs = {}
                for phase, name, key in conditions(grids[mesh], brief, code, cfg):
                    tasks.setdefault(key, brief)
                    first.setdefault(key, phase)
                    refs.setdefault(phase, {})[name] = key
                solutions[arm] = dict(code=code, passed=mask.bit_count(), by_phase=refs)
            requests[i] = dict(brief=brief, solutions=solutions)
    if counts != {"P6-P6": 142, "B8-B8": 330, "S8-S8": 220, "S16-S16": 722}:
        raise ValueError("Different cohort")
    return grids, requests, tasks, first


def regrade(row, key, brief, mesh):
    """The solver sees no support limit or objective. Recheck those for each request."""
    if row.get("mesh", key.mesh) != brief.mesh:
        raise ValueError("Different physical trajectory")
    if row["status"] == "unseated":
        result = dict(row, utility=-1.0, admissible=False, accurate=False)
    else:
        n = math.ceil(key.pitch * (key.pitches + 0.5 * key.cold) / key.dt)
        obs = {
            k: np.asarray(np.nan if v is None else v)
            for k, v in row.items()
            if k not in ("mesh", "status")
        }
        obs.update(state=kinetic.STATES.index(row["status"]), completion=row["steps"] / n)
        value, passed, accurate = kinetic.assess(obs, brief.support, brief.goal)
        result = dict(row, utility=float(value), admissible=bool(passed), accurate=bool(accurate))
    verify_trial(
        result,
        key.move(),
        key.trial(),
        key.mode(),
        asdict(brief),
        follower_teeth=mesh.follower.teeth,
    )
    return result


def context(cfg):
    return dict(
        config=fingerprint(cfg),
        source=digest(Path(__file__)),
        simulator=transfer.source_hashes(),
        compiled=transfer.compiled(),
    )


def measure(mesh, key, brief):
    mount = tandem.Mount(key.span, key.axial, key.clock)
    r = tandem.evaluate(mesh, mount, brief, key.trial(), pitches=key.pitches, dt=key.dt)
    raw = {k: v for k, v in r.items() if k not in {"admissible", "utility", "accurate"}}
    if regrade(raw, key, brief, mesh) != r:
        raise ValueError("Regrading changed the original trial")
    return raw


def record(root, token, key, brief, mesh, *, create=False):
    path = root / (key.token + ".json")
    spec = dict(context=token, settings=asdict(key))
    if create and not path.exists():
        data = measure(mesh, key, brief)
        atomic_json(path, dict(**spec, measurement=data, sha256=fingerprint(data)))
    r = json.loads(path.read_bytes())
    if any(r[k] != v for k, v in spec.items()) or r["sha256"] != fingerprint(r["measurement"]):
        raise ValueError("Different build, settings or results")
    regrade(r["measurement"], key, brief, mesh)
    return r["measurement"]


def study(root, source, cfg):
    data = Snapshot(source, sha256=cfg["source"])
    machines = Snapshot(root, sha256=cfg["machines"])
    return jobs(data, machines, cfg)


def run(a):
    cfg = json.loads(CFG.read_bytes())
    grids, requests, tasks, first = study(a.machines, a.labels, cfg)
    meta = context(cfg)
    token = fingerprint(meta)
    ordered = sorted(tasks, key=lambda k: k.token)
    counts = dict(Counter(first.values()))
    plan = dict(
        **meta,
        context=token,
        counts=counts,
        requests=len(requests),
        cases=fingerprint([k.token for k in ordered]),
    )
    folder = a.runs / token
    plan_path = folder / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_bytes()) != plan:
        raise ValueError("Different run directory")
    if not plan_path.exists():
        if a.verify:
            raise FileNotFoundError(plan_path)
        atomic_json(plan_path, plan)
    print(token, counts, len(requests), "requests", flush=True)

    def one(key):
        return record(folder, token, key, tasks[key], grids[key.mesh].mesh, create=not a.verify)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for phase in a.phases:
            keys = [key for key in ordered if first[key] == phase]
            flags = Counter()
            for j, row in enumerate(pool.map(one, keys), 1):
                flags[row["status"]] += 1
                if j % 100 == 0 or j == len(keys):
                    print(phase, j, "of", len(keys), dict(flags), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("machines", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("--runs", type=Path, default=Path("runs/robust-turns"))
    p.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    modes = ("short", "primary", "refined")
    p.add_argument("--phases", nargs="+", choices=modes, default=modes)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(args.runs.resolve().is_relative_to(x.resolve()) for x in (args.machines, args.labels)):
        p.error("Keep measurements outside the two datasets")
    pa.set_cpu_count(1)
    run(args)
