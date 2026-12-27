"""Commit a joint design before applying an installation error and simulating it."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import resources
from atompile.fetch import atomic_json, digest
from nanollm import demo

from . import joint, turn_live
from . import joint_agent as agent
from . import joint_trials as trial
from . import turn_arrays as ta


def settings(row, draw):
    study, recipe = trial.protocol()
    if draw is not None:
        if type(draw) is not int or not 0 <= draw <= 2**32 - 1:
            raise ValueError("Use an unsigned 32-bit installation number")
        study["installation"]["seed"] = f"joint-design-demo-{draw}"
    return trial.errors(row["id"], study), trial.cases(row, study, recipe)


def challengers(document, policy, against, manual):
    left = agent.selection(document, policy)
    if manual is None:
        right = agent.selection(document, against)
    else:
        program, code = manual
        if type(program) is not int or not 0 <= program < joint.N or code not in ta.CODES:
            raise ValueError("Choose a program and an XYZ code")
        b = turn_live.request(document["details"])
        right = agent.assembly(b, program, code)
        against = "manual"
    return [
        dict(role=role, program=r["program"], code=r["code"])
        for role, r in ((policy, left), (against, right))
    ]


def locate(m, c):
    if type(m) is not int or not 0 <= m < joint.N or c not in ta.CODES:
        raise ValueError("Unknown program or placement code")
    return f"{m:02d}-{c}"


def evaluate(row, entrants, *, draw, steps, workers):
    """Called in a temporary build after all policies have made their choices."""
    brief = turn_live.request(row["details"])
    if brief.mesh != joint.PAIR:
        raise ValueError("Joint design supports S8-H16")
    text = turn_live.center(brief)
    turn_live.check_prompt(row, text)
    prototypes = list(dict.fromkeys((p["program"], p["code"]) for p in entrants))
    for m, c in prototypes:
        locate(m, c)
        trial.geometry(m)
    offsets, conditions = settings(row, draw)
    order = [(m, c, dt, name) for m, c in prototypes for dt in steps for name in ta.CASES]

    def launch(key):
        m, c, dt, name = key
        return trial.simulate(brief, c, m, conditions[name], dt)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(order, pool.map(launch, order), strict=True))
    base = Path("results")
    base.mkdir()
    machines = {}
    for m, c in prototypes:
        label = locate(m, c)
        dest = base / label
        dest.mkdir()
        geometry = turn_live.structure(dest, trial.geometry(m), results[m, c, steps[0], "nominal"])
        series = []
        for dt in steps:
            tests = {k: results[m, c, dt, k] for k in ta.CASES}
            d = np.array([r["credit"] for r in tests.values()])
            series.append(
                dict(
                    dt_ps=dt,
                    utility=float(trial.utility(d)),
                    delivery=float(d.mean()),
                    worst=float(d.min()),
                    passed=sum(z["admissible"] for z in tests.values()),
                    tests=tests,
                )
            )
        machines[label] = dict(
            specification=agent.assembly(brief, m, c),
            pose=geometry,
            measurements=series,
        )
    atomic_json(
        base / "measurements.json",
        dict(
            format="nanollm-joint-simulation-v1",
            id=row["id"],
            entrants=entrants,
            installation=draw,
            errors=offsets,
            conditions=conditions,
            trajectories=len(order),
            machines=machines,
            sources=dict(
                study=joint.PIN,
                stress=turn_live.TESTS,
                menu=joint.MENU_PIN,
                cad={k: turn_live.CAD[k] for k in joint.KEYS},
            ),
        ),
    )


def stage(work):
    """Copy only the geometry and protocol needed by the independent worker."""
    turn_live.setup(work, joint.PAIR)
    demo.kernels(work)
    for src in [
        *[resources.DRIVE_PREVIEW.with_name(f"{k}.mmp.gz") for k in joint.KEYS],
        resources.MOORE_NOTICE,
        trial.jm.ROOT / joint.CONFIG,
        trial.jm.ROOT / joint.MENU,
    ]:
        dest = work / src.relative_to(trial.jm.ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)


def simulate(
    out,
    document,
    *,
    policy="league",
    against="intact",
    manual=None,
    draw=None,
    workers=2,
    refine=False,
):
    """Use only sealed choices in the child. It cannot access any neural policy outcomes."""
    out = Path(out)
    if out.is_symlink() or out.exists():
        raise FileExistsError("Use a new directory for the simulation")
    if type(workers) is not int or not 1 <= workers <= 4 or type(refine) is not bool:
        raise ValueError("Choose one to four workers and a boolean refinement flag")
    if document.get("format") != agent.FORMAT:
        raise ValueError("Use a joint design decision")
    contenders = challengers(document, policy, against, manual)
    for entry in contenders:
        locate(entry["program"], entry["code"])
    row = {k: document[k] for k in ("prompt", "details", "id", "mesh")}
    offsets, conditions = settings(row, draw)
    steps = [0.005, 0.0025] if refine else [0.005]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, TemporaryDirectory(dir=out.parent) as dest:
        work = Path(tmp)
        stage(work)
        atomic_json(work / "decision.json", document)
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import sys,json\nsys.path.insert(0,'.')\nfrom nanollm.gears.joint_live import evaluate\nevaluate(**json.load(sys.stdin))",
            ],
            cwd=work,
            input=json.dumps(
                dict(row=row, entrants=contenders, draw=draw, steps=steps, workers=workers),
                allow_nan=False,
            ),
            text=True,
            check=True,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
            },
        )
        built = work / "results"
        report = json.loads((built / "measurements.json").read_bytes())
        if (
            report["id"] != document["id"]
            or report["entrants"] != contenders
            or report["conditions"] != conditions
            or report["errors"] != offsets
        ):
            raise ValueError("Simulation differed from committed request")
        for label, model in report["machines"].items():
            item = model["specification"]
            if label != locate(item["program"], item["code"]):
                raise ValueError("Mismatched output directory")
            if model["pose"] is not None:
                for suffix in ("xyz", "npz"):
                    if (
                        digest(built / label / f"pose.{suffix}")
                        != model["pose"][suffix + "_sha256"]
                    ):
                        raise ValueError("Changed initial geometry")
        shutil.copyfile(work / "decision.json", built / "decision.json")
        shutil.copyfile(resources.MOORE_NOTICE, built / resources.MOORE_NOTICE.name)
        prepared = Path(dest) / "candidate"
        shutil.copytree(built, prepared)
        if out.is_symlink() or out.exists():
            raise FileExistsError("Output directory no longer available")
        prepared.rename(out)
    return report
