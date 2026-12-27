"""Reintegrate a recorded repair session and build an offline motion comparison."""

from __future__ import annotations

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile import resources
from atompile.fetch import digest
from nanollm.gears import tandem
from nanollm.rival import command, game, portable, program, session

TEMPLATE = Path(__file__).with_name("replay.html")
CHANNELS = (0, 1, 2, 4, 8, 9)


def body(mesh, side, code):
    """Coordinates already incorporate this installation's starting driver tooth."""
    variant = game.joint.parts_bank()[side][code]
    atoms = (mesh.driver, mesh.follower)[side].atoms
    n = len(atoms)
    caps = len(variant.caps)
    if n != len(variant.retained) + caps or caps and (atoms.numbers[-caps:] != 1).any():
        raise ValueError("Changed cap ordering")
    raw = np.rint(atoms.xyz * 100)
    if np.max(np.abs(raw)) > 32767 or not np.isin(atoms.numbers, [1, 6]).all():
        raise ValueError("Positions outside the rotor format")
    # Signed 0.01 Å units plus atom type. Added terminal hydrogens have type 2.
    mark = atoms.numbers.copy()
    if caps:
        mark[-caps:] = 2
    values = np.column_stack([raw, mark]).astype("<i2")
    return dict(
        count=n,
        caps=caps,
        removed=len(variant.removed),
        cut=code,
        points=base64.b64encode(values.tobytes()).decode("ascii"),
    )


def sample(t):
    """Keep true frames at the largest force, closest approach and largest phase error.

    Preserve these three extrema within every time bucket, along with evenly
    spaced positions for the playback clock and the exact launch boundaries.
    """
    if (
        t.ndim != 2
        or t.shape[1] != 10
        or len(t) < 1
        or not np.isfinite(t).all()
        or np.any(np.diff(t[:, 0]) <= 0)
    ):
        raise ValueError("Expected consecutive motion samples")
    edges = np.linspace(0, len(t), min(160, len(t)) + 1, dtype=int)
    ids = {0, len(t) - 1}
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        ids.update(
            [
                a,
                (a + b - 1) // 2,
                a + np.argmax(abs(t[a:b, 4])),
                a + np.argmin(t[a:b, 8]),
                a + np.argmax(t[a:b, 9]),
            ]
        )
    indices = sorted(ids)
    chosen = t[indices][:, CHANNELS]
    peaks = [
        indices.index(i) for i in (np.argmax(t[:, 9]), np.argmin(t[:, 8]), np.argmax(abs(t[:, 4])))
    ]
    return dict(
        size=len(t),
        extent=float(t[-1, 0]),
        peaks=peaks,
        count=len(indices),
        path=base64.b64encode(chosen.astype("<f4").tobytes()).decode("ascii"),
    )


def physical(mesh, mount, case, original, mode):
    shifted = mount.shift(case["span_delta"], case["axial_delta"])
    try:
        motion = tandem.run(
            mesh,
            shifted,
            load_pn_nm=case["load_pn_nm"],
            pitch_ps=case["pitch_ps"],
            pitches=mode["pitches"],
            dt=mode["dt"],
            cold=case["cold"],
            scale=case["scale"],
        )
    except ValueError as ex:
        if (
            original["status"] == "unseated"
            and str(ex) == original["reason"]
            and str(ex)
            in (
                "No initial collision-free mesh",
                "Initial load is outside the engagement",
                "Unresolved initial load",
            )
        ):
            return None
        raise
    for k, v in motion.metrics.items():
        if v != original.get(k):
            raise ValueError(f"Motion differs at {k}. Replay the edits on this host first.")
    return sample(motion.trace)


def intervention(history, record):
    """Recompute the optional second edit without attributing its geometry to the model."""
    if "on_repeat" not in record:
        return {}
    note = record["on_repeat"]
    if not history.finished or not isinstance(note, dict):
        raise ValueError("Expected both repair attempts and the target decision")
    entries = list(history.entries())
    expected = command.decision(
        history.first,
        game.Build(*entries[1]["build"]),
        note["proposed"],
        game.Build(*note["target"]),
    )
    if note != expected or entries[2]["edit"] != expected["used"]:
        raise ValueError("Unverified second edit or target")
    return {"on_repeat": expected}


def attribution(info, history, pin):
    source = info["model"]
    if source["kind"] == "live":
        from nanollm.workshop import assess

        name = source["policy"]
        if (
            not pin
            or len(pin) != 64
            or any(c not in "0123456789abcdef" for c in pin)
            or source["model"] != pin
            or name not in command.POLICIES
            or not history.finished
        ):
            raise ValueError("Supply the matching adapter manifest digest for a live session")
        if "on_repeat" in source:
            raise ValueError("A live target belongs to the second prediction")
        steps = list(history.entries())
        extra = {}
        for k, record in enumerate(source["predictions"]):
            if k >= session.LIMIT:
                raise ValueError("Too many replies")
            q = program.describe(
                game.Build(*steps[k]["build"]), history.installation, steps[k]["measurements"]
            )
            expected = steps[k + 1]["edit"]
            if "on_repeat" in record:
                if k != session.LIMIT - 1:
                    raise ValueError("Only the last reply can be redirected")
                extra = intervention(history, record)
                expected = extra["on_repeat"]["proposed"]
            if record["prompt"] != q or record["reply"]["codes"] != [expected]:
                raise ValueError("Prediction does not match the session")
            assess.verify_greedy(record["reply"], [q], [name])
        if len(source["predictions"]) != session.LIMIT:
            raise ValueError("Missing predictions")
        return dict(kind="live", model=pin, policy=name, **extra)
    if pin:
        raise ValueError("Expected a live model run")
    if source["kind"] == "manual":
        return dict(kind="manual", **intervention(history, source))
    if source["kind"] != "replayed_actions" or source["policy"] not in command.POLICIES:
        raise ValueError("Different command source")
    return dict(kind="replayed_actions", policy=source["policy"], **intervention(history, source))


def check(data, info, pin):
    history = portable.replay(data, info)
    return history, attribution(info, history, pin)


def fixed_cut(history, measure):
    """A fixed physical control outside the editor's requests and winner selection."""
    b = history.first
    fixed = game.Build(0, 59, b.span, b.axial, b.clock)
    s = history.installation
    return [game.pack(fixed, s, measure(fixed, s, mode)) for mode in (session.MODE, session.TEST)]


def run_cases(pool, entries, stress):
    samples = stress.trials()
    cases = []
    parts = {}
    for j, record in enumerate(entries):
        build = game.Build(*record["build"])
        mesh, mount = game.placement(build, stress)
        mode = record.get("mode", session.MODE)
        measurements = record["measurements"]
        starts = [
            pool.submit(physical, mesh, mount, c, r, mode)
            for c, r in zip(samples, measurements, strict=True)
        ]
        keys = [f"S8-{build.driver}", f"H16-{build.follower}"]
        for side, key in enumerate(keys):
            if key not in parts:
                parts[key] = body(mesh, side, build.program[side])
        case = dict(
            build=build.program,
            parts=keys,
            move=record.get("edit"),
            fault=record.get("fault_before"),
            issue=program.diagnosis(measurements),
            score=record["summary"]["grade"],
            passed=record["summary"]["passed"],
            fine="mode" in record,
            spacing=mount.span + samples[0]["span_delta"],
            axial=mount.axial + samples[0]["axial_delta"],
            trials=[
                dict(failed=r["failed"], credit=r["credit"], motion=job.result())
                for r, job in zip(measurements, starts, strict=True)
            ],
        )
        if record.get("control"):
            case["control"] = True
        cases.append(case)
        print(j, case["passed"], round(case["score"], 7), flush=True)
    return cases, parts


def load(folder, workers=2, pin=None, *, one_cut=False):
    session.configure()
    data = command.read(folder / "session.json")
    info = command.read(folder / "result.json")
    history, provenance = check(data, info, pin)
    stress = history.installation
    samples = stress.trials()
    with ThreadPoolExecutor(workers) as pool:
        entries = list(history.entries())
        if info["refinement"] is not None:
            entries.append(info["refinement"])
        extra = []
        if one_cut:
            extra = fixed_cut(history, session.simulate(pool))
            entries.append(dict(control=True, **extra[0]))
            entries.append(dict(control=True, mode=dict(session.TEST), **extra[1]))
        cases, parts = run_cases(pool, entries, stress)
    return dict(
        session=digest(folder / "session.json"),
        verdict=digest(folder / "result.json"),
        choices=cases,
        fixed_trials=extra,
        source=provenance,
        load=samples[0]["load_pn_nm"],
        pitch=samples[0]["pitch_ps"],
        tooth=stress.start,
        width=samples[0]["scale"],
        winner=history.choice,
        parts=parts,
        license=resources.MOORE_NOTICE.read_text(),
        faults=program.FAULTS,
    )


def nominal(path, workers=2):
    """Reintegrate twelve nominal starts using only the three precommitted mountings."""
    from nanollm.rival import results
    from nanollm.workshop import permanent

    session.configure()
    data = command.read(path)
    book = permanent.locked(permanent.SEAL, data["selection"])
    names = {
        "original": "Original",
        "trained": "Self-play",
        "trained_adjusted": "Self-play + adjustment",
    }
    if data["designs"].keys() != names.keys():
        raise ValueError("Unexpected set of mountings")
    entries = []
    duty = game.Installation(0, *[0.0] * 5)
    for role in names:
        example = data["designs"][role]
        info = example["result"]
        history, _ = check(example["session"], info, None)
        if (
            history.attempts != 0
            or history.first.program != book["deployments"][role]
            or history.installation != duty
            or info["refinement"] is None
            or info["refinement"]["summary"]["passed"] != 4
        ):
            raise ValueError("Different nominal request or result")
        entries.append(info["refinement"])
    with ThreadPoolExecutor(workers) as pool:
        cases, parts = run_cases(pool, entries, duty)
    for label, case, entry in zip(names.values(), cases, entries, strict=True):
        work = results.scores([[entry["measurements"]]])
        case.update(
            label=label, load_ev=float(work["useful"].sum()), cost_ev=float(work["cost"].sum())
        )
        for trial, out, used in zip(
            case["trials"], work["useful"].ravel(), work["cost"].ravel(), strict=True
        ):
            trial.update(load_ev=float(out), cost_ev=float(used))
    sample = duty.trials()[0]
    return dict(
        session=digest(path),
        verdict=data["selection"],
        choices=cases,
        source=dict(kind="mounts"),
        load=sample["load_pn_nm"],
        pitch=sample["pitch_ps"],
        tooth=duty.start,
        width=sample["scale"],
        initial=1,
        parts=parts,
        license=resources.MOORE_NOTICE.read_text(),
        faults=program.FAULTS,
    )


def write(data, path):
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=True).replace(
        "<", r"\u003c"
    )
    html = TEMPLATE.read_text()
    if html.count("{{MEASUREMENTS}}") != 1 or path.suffix != ".html":
        raise ValueError("Expected a single data slot and a new .html file")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        f.write(html.replace("{{MEASUREMENTS}}", payload))
    print(path, digest(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Repair directory or nominal comparison JSON")
    p.add_argument(
        "--mounts", action="store_true", help="Read the permanent designs at nominal load"
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model-sha256")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument(
        "--one-cut",
        action="store_true",
        help="Also measure cuts 000/059 on the original mounting at both steps, outside selection",
    )
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        p.error("Choose a new file")
    if a.mounts:
        if a.model_sha256 or a.one_cut:
            p.error("Nominal starts have no online edits or alternative cuts")
        write(nominal(a.folder, a.workers), a.out)
    else:
        write(load(a.folder, a.workers, a.model_sha256, one_cut=a.one_cut), a.out)


if __name__ == "__main__":
    main()
