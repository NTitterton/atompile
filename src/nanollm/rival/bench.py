"""Run the same four direct launches from a wheel or a read-only checkout."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile import resources
from atompile.fetch import atomic_json
from nanollm import demo
from nanollm.gears import joint, turn_live

from . import game, portable, program, session


def request(value):
    """Convert physical units once. The internal installation coordinates are normalized."""
    cfg = session.configure()
    if not isinstance(value, dict) or set(value) != {"machine", "installation"}:
        raise ValueError("Supply exactly a machine and an installation")
    spec = value["machine"]
    if not isinstance(spec, dict) or set(spec) != {"driver", "follower", "span", "axial", "clock"}:
        raise ValueError("Expected driver, follower, span, axial and clock")
    build = game.Build(**spec)
    inputs = value["installation"]
    tolerance = cfg["tolerance"]
    fields = {
        "span_error_angstrom": (0, tolerance["span_angstrom"]),
        "axial_error_angstrom": (0, tolerance["axial_angstrom"]),
        "load_pn_nm": (cfg["duty"]["load"], tolerance["load_pn_nm"]),
        "pitch_ps": (cfg["duty"]["pitch"], tolerance["pitch_ps"]),
        "sigma_multiplier": (1, tolerance["diameter"]),
    }
    if not isinstance(inputs, dict) or set(inputs) != {"start", *fields}:
        raise ValueError(
            "Supply starting tooth, mounting errors, load, period and diameter multiplier"
        )
    normalized = []
    for k, (center, scale) in fields.items():
        v = inputs[k]
        if type(v) not in (int, float) or not center - scale <= v <= center + scale:
            raise ValueError(f"{k} is outside [{center - scale:g}, {center + scale:g}]")
        normalized.append(min(1.0, max(-1.0, (v - center) / scale)))
    return build, game.Installation(inputs["start"], *normalized)


def brief(build, stress):
    trial = stress.trials()[0]
    return dict(
        machine=asdict(build),
        installation=dict(
            start=stress.start,
            span_error_angstrom=trial["span_delta"],
            axial_error_angstrom=trial["axial_delta"],
            load_pn_nm=trial["load_pn_nm"],
            pitch_ps=trial["pitch_ps"],
            sigma_multiplier=trial["scale"],
        ),
    )


def worker():
    session.configure()
    with ThreadPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        simulate = session.simulate(pool)
        for command in sys.stdin:
            data = json.loads(command)
            b = game.Build(*data["build"])
            s = game.Installation(*data["stress"])
            run = simulate(b, s, session.TEST if data["refine"] else session.MODE)
            print(json.dumps(run, allow_nan=False, separators=(",", ":")), flush=True)


@contextmanager
def workshop(*, steady=False):
    """An isolated build for prescribed speed or constant torque, even from a wheel."""
    session.configure()
    src = resources.DRIVE_PREVIEW.parents[2]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        demo.kernels(work, steady=steady)
        for file in (
            *[resources.DRIVE_PREVIEW.with_name(k + ".mmp.gz") for k in joint.KEYS],
            resources.MOORE_NOTICE,
            src / turn_live.RECIPES,
            game.CONFIG,
        ):
            target = work / file.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        yield work


@contextmanager
def simulator(workers=2):
    """Each process keeps the same privately built kernels for multiple edits."""
    if type(workers) is not int or workers not in range(1, 5):
        raise ValueError("Choose from one to four launch workers")
    with workshop() as work:
        child = (
            "import sys\nsys.path.insert(0,'.')\nfrom nanollm.rival.bench import worker\nworker()"
        )
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", "-c", child, str(workers)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=work,
            env=dict(
                os.environ,
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1",
            ),
        ) as process:

            def measure(build, stress, mode):
                if mode not in (session.MODE, session.TEST):
                    raise ValueError("Only physical launches at 20 or 5 fs")
                packet = dict(
                    build=build.program, stress=stress.vector, refine=mode == session.TEST
                )
                process.stdin.write(json.dumps(packet, allow_nan=False) + "\n")
                process.stdin.flush()
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError("The isolated gear simulator exited during a launch")
                return game.check(build, stress, mode, json.loads(line))

            try:
                yield measure
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.returncode:
                raise RuntimeError("The isolated simulator failed")


def experiment(run, build, stress, edits, *, previous=None):
    if previous is None:
        history = session.Session(stress, build, run(build, stress, session.MODE))
    else:
        history = portable.replay(previous)
        if history.first != build or history.installation != stress:
            raise ValueError("Cannot change the installation in an ongoing repair")
    for edit in edits:
        history.append(edit, simulate=run)
    return history


def check_winner(history, run):
    """Freeze the tie-broken decision before spending any smaller-step simulations."""
    b, rows = history.best
    x = run(b, history.installation, session.TEST)
    return dict(
        mode=dict(session.TEST),
        candidate=history.choice,
        verdict_changes=sum(
            a["admissible"] != z["admissible"] for a, z in zip(rows, x, strict=True)
        ),
        **game.pack(b, history.installation, x),
    )


def write(dest, history, *, check=None, source=None):
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new directory for the measured assembly")
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = history.record()
    session.Session.replay(data)
    labels = game.settings()["tolerance"]["cases"]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp) / "results"
        target.mkdir()
        machine, group = history.best
        mesh, _ = game.placement(machine, history.installation)
        poses = {}
        for label, row in zip(labels, group, strict=True):
            if row["status"] == "unseated":
                poses[label] = None
                continue
            folder = target / label
            folder.mkdir()
            poses[label] = turn_live.structure(folder, mesh, row)
        # If every attempt fails to seat, still provide the two separate unmounted parts.
        if not any(poses.values()):
            from numpy import savez_compressed

            for name, gear in (("driver", mesh.driver), ("follower", mesh.follower)):
                savez_compressed(
                    target / (name + ".npz"),
                    atomic_numbers=gear.atoms.numbers,
                    positions_angstrom=gear.atoms.xyz,
                    bonds=gear.bonds,
                )
        shutil.copyfile(resources.MOORE_NOTICE, target / resources.MOORE_NOTICE.name)
        atomic_json(target / "session.json", data)
        atomic_json(target / "request.json", brief(history.first, history.installation))
        result = dict(
            protocol=game.PIN,
            model=source,
            selected=history.choice,
            **brief(machine, history.installation),
            summary=game.report(group),
            starts=poses,
            refinement=check,
        )
        if not history.finished:
            (target / "prompt.txt").write_text(history.observation(), encoding="utf8")
        atomic_json(target / "result.json", result)
        if dest.is_symlink() or dest.exists():
            raise FileExistsError("Destination became occupied")
        target.rename(dest)
    return result


def summary(history, result):
    for row in history.entries():
        b, v = row["build"], row["summary"]
        title = "Opening"
        if row["edit"]:
            move = program.Edit.parse(row["edit"])
            fault = program.FAULTS[row["fault_before"]]
            title = f"Edit {row['index']} {row['edit']} (called {program.FAULTS[move.fault]}, observed {fault})"
        flag = "  selected" if row["index"] == history.choice else ""
        print(f"{title}  cuts {b[0]:03d}/{b[1]:03d}  mount {b[2]:g} {b[3]:g} A  register {b[4]}")
        print(f"  {v['passed']}/4 passed  score {v['grade']:.3%}{flag}")
    if result["refinement"] is not None:
        check = result["refinement"]
        v = check["summary"]
        print(
            f"5 fs check  {v['passed']}/4 passed  score {v['grade']:.3%}  {check['verdict_changes']} verdicts changed"
        )
