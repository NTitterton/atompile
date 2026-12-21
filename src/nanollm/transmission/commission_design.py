"""Start with a paired motor reading and export an explicit adjusted atomic machine."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm import replay
from nanollm.gears import exchange, large, retrofit

from . import commission as trial
from . import commission_choices as policy
from . import coupled


def configure(p):
    p.add_argument("request", type=Path, help="JSON installation, including simulator settings")
    p.add_argument(
        "dest", type=Path, help="Fresh directory for the adjusted motor, motion and decision"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--adapter", type=Path, help="Selected S16–S32 adapter. Also saves prediction.json"
    )
    group.add_argument(
        "--recorded", type=Path, help="A saved prediction for this exact motor reading"
    )
    group.add_argument("--code", choices=trial.CODES, help="Run one explicit adjustment, e.g. 111")
    p.add_argument(
        "--stride", type=int, default=75, help="Keep one row per N steps, plus endpoints"
    )
    p.add_argument(
        "--condition",
        choices=["warm", "half", "cold"],
        default="warm",
        help="Apply the adjustment under standard, half step, or rest conditions",
    )


def installation(data):
    if (
        not isinstance(data, dict)
        or set(data) != {"span", "axial", "scale", "load", "start"}
        or type(data["load"]) is not int
        or not 630 <= abs(data["load"]) <= 1170
        or type(data["start"]) is not int
        or not 0 <= data["start"] < 32
        or any(
            type(data[k]) not in (float, int) or not lo <= data[k] <= hi
            for k, lo, hi in (("span", 140.4, 141.0), ("axial", 3.0, 5.0), ("scale", 0.99, 1.01))
        )
    ):
        raise ValueError(
            "Expected span in [140.4,141], axial in [3,5], scale in [0.99,1.01], "
            "integer signed load magnitude 630 through 1170 and start 0 through 31"
        )
    return dict(data, role="test", window=0, repeated=True)


def brief(case):
    return dict(version="commission-v1", load=case["load"], span=case["span"], axial=case["axial"])


def decision(folder, args, case, text):
    if args.code is not None:
        if args.code not in trial.CODES:
            raise ValueError("Unknown adjustment")
        return args.code, dict(source="manual")
    target = folder / "prediction.json"
    if args.adapter:
        from nanollm.posttrain.inference import Designer

        manifest = args.adapter / "designer.json"
        info = trial.read(manifest)
        if info["choice"].get("format") != "commission-v1" or info["choice"]["plan"] != trial.LOCK:
            raise ValueError("Use a commissioning adapter")
        designer = Designer.open(args.adapter)
        replay.record(designer, "drive", brief(case), text, [trial.CODES], manifest, target)
    else:
        shutil.copyfile(args.recorded, target)
    recorded = replay.Recorded.open(target, "drive", brief(case))
    reply = recorded.predict(text, trial.CODES, keep=len(trial.CODES))
    return reply["moves"][0], dict(
        source="live" if args.adapter else "recorded",
        weights=recorded.data["weights_sha256"],
        adapter=recorded.data["adapter_sha256"],
        **reply,
    )


def assemble(folder, spec, case, key, stride):
    move, start, point, n = trial.request(spec, key)
    pair, mount = large.build(spec["plan"], move, start)
    d, trace = coupled.run(
        pair, mount, point, pitches=n, stiffness=100.0, zeta=0.3, cold=key[2] == "cold", record=True
    )
    trial.verify(spec, key, d)
    pose = pair.poses(0, mount.clock, mount.span, mount.axial)
    files = {}
    if trace is not None:
        pose[:2] = trace[0, 1:3]
        if trace.shape != (d["steps"] + 1, len(coupled.COLUMNS)) or any(
            trace[-1, j] != d[k] for j, k in ((5, "load_work_ev"), (-1, "mount_heat_ev"))
        ):
            raise ValueError("Inconsistent final energy registers")
        steps = np.unique(np.r_[np.arange(0, len(trace), stride), d["steps"] // 2, d["steps"]])
        np.savez_compressed(
            folder / "motor.npz", steps=steps, trace=trace[steps], columns=np.array(coupled.COLUMNS)
        )
        files["motor.npz"] = digest(folder / "motor.npz")
    a, b = (retrofit.variants(k)[c] for k, c in zip(("S16", "S32"), move[:2], strict=True))
    files.update(exchange.write_geometry(folder, pair, pose, [a, b]))
    return dict(
        program=move,
        metrics=d,
        files=files,
        initial_pose_rad_rad_angstrom_angstrom=pose.tolist(),
        atoms=len(a.part.atoms) + len(b.part.atoms),
        bonds=len(a.part.bonds) + len(b.part.bonds),
        seated=trace is not None,
        trace_stride=stride,
    )


def run(args):
    if args.dest.exists() or args.dest.is_symlink() or not 1 <= args.stride <= 7500:
        raise ValueError("Provide a fresh directory and a stride between 1 and 7500")
    case = installation(trial.read(args.request))
    spec = dict(plan=trial.plan(), windows=dict(test=[case]))
    ref = "test", 0, "read", "111"
    reading = trial.simulate(spec, ref)
    trial.verify(spec, ref, reading)
    text = policy.prompt(case, reading)
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.dest.parent) as temp:
        folder = Path(temp) / "drive"
        folder.mkdir()
        code, response = decision(folder, args, case, text)
        key = "test", 0, args.condition, code
        result = assemble(folder, spec, case, key, args.stride)
        if args.code is None:
            result["files"]["prediction.json"] = digest(folder / "prediction.json")
        report = dict(
            version="commissioned-pair-v1",
            request=trial.read(args.request),
            prompt=text,
            observation=reading,
            reply=response,
            code=code,
            mode=args.condition,
            **result,
        )
        atomic_json(folder / "commission.json", report)
        folder.rename(args.dest)
    metrics = result["metrics"]
    print("adjustment", code, "program", result["program"], result["atoms"], "atoms")
    print("status", metrics["status"], "failures", metrics["failures"], "credit", metrics["credit"])
    print(args.dest / "commission.json")
    return report
