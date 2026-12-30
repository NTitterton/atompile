"""Recover two prescribed, unmodified torque traces for each measured gallery drawing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from atompile import motion_trials
from atompile.fetch import digest
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN
from nanollm.workshop import five_loads as drive

if __package__:
    from . import crossed_motion, service_motion
else:
    import crossed_motion
    import service_motion

SPEC = Path("configs/gallery-motion.json")
PIN = "15a7153e407d686acd70dbefc3989daac1ff70481885a6441053c7b324c2eb4e"
SOURCES = {"service-motion": service_motion, "crossed-motion": crossed_motion}
PANEL = "1.25fs"
TRIALS = ("moving_forward", "cold_forward")
STRIDE = 1050
SAMPLES = 513
DRIVER = 0
BIAS = math.pi + 5.5 * math.tau / 16
OUT = Path("site/motion.js")
REPORT = Path("reports/gallery-motion.json")
PREFIX = b"window.nanoMotion = "
encode = service_motion.encode


def config():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Changed animation sampling plan")
    cfg = json.loads(SPEC.read_bytes())
    if any(digest(Path(k)) != v for k, v in cfg["sources"].items()):
        raise ValueError("Changed gallery or simulator input")
    if not (
        cfg["stride"] == STRIDE
        and cfg["position"] == DRIVER
        and tuple(cfg["conditions"]) == TRIALS
        and cfg["step"] == PANEL
        and service_motion.motion.indices(DRIVER) == (0, 5, 5)
    ):
        raise ValueError("Wrong replay selection")
    return cfg


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def compact(trace, row):
    if trace is None:
        if row["status"] != "unseated" or row["steps"]:
            raise ValueError("Missing trajectory")
        return None, []
    if (
        row["status"] not in {"slipped", "collision", "completed"}
        or trace.shape != (row["steps"] + 1, 14)
        or trace.dtype.kind != "f"
        or trace.dtype.itemsize != 8
        or not np.isfinite(trace).all()
        or trace[0, 0] != 0
        or trace[0, 1] != 0
        or trace[0, 2] != BIAS + math.tau / 16 * row["initial_phase_teeth"]
        or trace[-1, 0] != row["elapsed_ps"]
        or trace[-1, 5] != row["load_work_ev"]
        or np.any(np.diff(trace[:, 5]) < 0)
        or not np.allclose(trace[:, 0], np.arange(len(trace)) * row["dt_ps"], atol=1e-10, rtol=0)
        or not math.isclose(trace[-1, 1] / math.tau, row["driver_turns"], abs_tol=1e-14)
        or not math.isclose(
            (trace[-1, 2] - trace[0, 2]) / math.tau, row["follower_turns"], abs_tol=1e-14
        )
    ):
        raise ValueError("Mismatched angular trajectory or work")
    peak = float(np.linalg.norm(trace[:, 7:10], axis=1).max() * EV_PER_ANGSTROM_TO_NN)
    if not math.isclose(peak, row["peak_reaction_nn"], rel_tol=1e-13):
        raise ValueError("Different peak bearing reaction")
    take = list(range(0, len(trace), STRIDE))
    if take[-1] != len(trace) - 1:
        take.append(len(trace) - 1)
    x = trace[take][:, [0, 1, 2, 5]].copy()
    x[:, 2] -= BIAS
    if len(x) > SAMPLES or row["status"] == "completed" and len(x) != SAMPLES:
        raise ValueError("Wrong length of preview")
    return sha(np.ascontiguousarray(trace, dtype="<f8").tobytes()), x.tolist()


def launch(inputs, name, label):
    rig = service_motion.Rig(name, inputs.meshes[name], DRIVER)
    case = next(
        q for motor, start, q in service_motion.cases(0) if motor == "torque" and start == label
    )
    mode = drive.mode(PANEL)
    traces = []

    def capture(mesh, req, _result, trace):
        if (
            drive.signature(mesh.driver) != inputs.record["drawings"][name]["driver"]
            or drive.signature(mesh.follower) != inputs.record["drawings"][name]["follower"]
            or req.start != 0
            or req.loads != (1070,)
            or req.dt_ps != 0.00125
        ):
            raise ValueError("Different indexed mounting")
        traces.append(trace)

    row = drive.rows.launch(rig, case, mode, "torque", inspect=capture)
    drive.rows.check(rig, case, mode, "torque", row)
    if (
        row["clock"] != 5
        or row["span_angstrom"] != 81.5
        or row["axial_angstrom"] != -5.75
        or row["pitches"] != 16
        or row["torque_pn_nm"] != 535
        or row["dt_ps"] != 0.00125
        or row["requested_steps"] != 537600
        or row["cold"] != (label == "cold_forward")
    ):
        raise ValueError("Wrong drive or integration grid")
    (trace,) = traces
    stamp, samples = compact(trace, row)
    return dict(scalar=sha(encode(row)), trajectory=stamp, samples=samples)


def clips():
    settings = config()
    groups = {}
    for key, work in SOURCES.items():
        inputs = work.prepare(True)
        if len(inputs.meshes) != settings["observations"][key]:
            raise ValueError("Incomplete gallery")
        group = {}
        for name in sorted(inputs.meshes):
            group[name] = {kind: launch(inputs, name, kind) for kind in TRIALS}
            print(key, name, len(group[name]), flush=True)
        groups[key] = group
    return dict(plan=PIN, groups=groups)


def compare(samples, record, coarse, fine):
    if samples["scalar"] != sha(encode(record)):
        raise ValueError("Different measured start")
    rows = samples["samples"]
    if not rows:
        if record["status"] != "unseated" or samples["trajectory"] is not None:
            raise ValueError("Missing replay")
    else:
        if (
            len(rows) != 1 + math.ceil(record["steps"] / STRIDE)
            or rows[0][0] != 0
            or rows[-1][0] != record["elapsed_ps"]
            or rows[-1][-1] != record["load_work_ev"]
            or any(len(row) != 4 or any(not math.isfinite(x) for x in row) for row in rows)
            or any(
                rows[i][0] >= rows[i + 1][0] or rows[i][-1] > rows[i + 1][-1]
                for i in range(len(rows) - 1)
            )
        ):
            raise ValueError("Invalid replay samples")
    return dict(
        **samples,
        status=record["status"],
        peak_nN=record.get("peak_reaction_nn"),
        passed_5fs=coarse["ok"],
        passed_1_25fs=fine["ok"],
        failures_5fs=coarse["rejected"] + (["supply"] if coarse["blocked"] else []),
        failures_1_25fs=fine["rejected"] + (["supply"] if fine["blocked"] else []),
        supply_eV=fine["supply_eV"],
        mean_torque_pN_nm=fine["mean_torque_pN_nm"],
    )


def join(block, rows, matrix):
    if set(block) != set(matrix):
        raise ValueError("Different set of rigid drawings")
    starts = {row["key"][2]: row["records"] for row in rows if row["key"][:2] == [PANEL, 0]}
    if set(starts) != set(matrix):
        raise ValueError("Missing position-zero rows")
    results = {}
    for name, panels in matrix.items():
        flags = motion_trials.matched(panels)
        counts = motion_trials.counts(flags)
        record = {}
        for label in TRIALS:
            p = next(
                x["result"] for x in starts[name] if x["drive"] == "torque" and x["start"] == label
            )
            k = (DRIVER, "torque", label)
            record[label] = compare(block[name][label], p, panels["5fs"][k], panels[PANEL][k])
        results[name] = dict(
            speed=sum(counts["speed"].values()),
            torque=sum(counts["torque"].values()),
            passing=int(flags.sum()),
            trials=record,
        )
    return results


def twin(path):
    return path.with_name(path.name + ".repeat")


def stamp(path):
    return encode(dict(plan=PIN, driver=digest(Path(__file__)), sha256=digest(path)))


def final(path, service, crossed):
    settings = config()
    once(twin(path), stamp(path), True)
    data = json.loads(path.read_bytes())
    if data.get("plan") != PIN or data["groups"].keys() != SOURCES.keys():
        raise ValueError("Different animation plan")
    outputs = {}
    for name, pin in zip(SOURCES, (service, crossed), strict=True):
        work = SOURCES[name]
        if digest(work.OUT) != pin:
            raise ValueError("Use the complete published motion results")
        inputs = work.prepare(False)
        rows = work.store.read(work.RAW, work.store.LIMIT)
        official = work.evaluate(inputs, rows)
        if encode(dict(**official, archive=digest(work.RAW))) != work.OUT.read_bytes():
            raise ValueError("Changed motion archive")
        matrix = motion_trials.matrix(inputs.record["drawings"], inputs.settings, rows)
        if set(matrix).intersection(outputs):
            raise ValueError("Duplicated drawing")
        outputs.update(join(data["groups"][name], rows, matrix))
    result = dict(
        version=settings["version"],
        plan=PIN,
        geometry=settings["sources"]["site/machines.js"],
        service=service,
        crossed=crossed,
        columns=settings["columns"],
        designs=outputs,
    )
    raw = PREFIX + encode(result).strip() + b";\n"
    if b"<" in raw or len(raw) > 3_000_000:
        raise ValueError("Unexpected animation payload")
    receipt = dict(
        plan=PIN,
        service=service,
        crossed=crossed,
        raw=digest(path),
        script=digest(Path(__file__)),
        drawings=len(outputs),
        bytes=len(raw),
        sha256=sha(raw),
        runs=sum(len(row["trials"]) for row in outputs.values()),
        samples=sum(
            len(shot["samples"]) for v in outputs.values() for shot in v["trials"].values()
        ),
    )
    return raw, encode(receipt)


def once(p, blob, verify):
    if verify:
        if p.is_symlink() or p.read_bytes() != blob:
            raise ValueError("Replay changed")
    else:
        with p.open("xb") as out:
            out.write(blob)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("record", "repeat", "publish", "verify"))
    cli.add_argument("--capture", type=Path, required=True)
    cli.add_argument("--service")
    cli.add_argument("--crossed")
    args = cli.parse_args()
    if args.mode in ("record", "repeat"):
        if args.service or args.crossed:
            cli.error("No grade files at measurement time")
        once(args.capture, encode(clips()), args.mode == "repeat")
        if args.mode == "repeat":
            once(twin(args.capture), stamp(args.capture), twin(args.capture).exists())
        print(digest(args.capture), flush=True)
    else:
        if not args.service or not args.crossed:
            cli.error("Use the published digests for both studies")
        data, receipt = final(args.capture, args.service, args.crossed)
        once(OUT, data, args.mode == "verify")
        once(REPORT, receipt, args.mode == "verify")
        print(digest(REPORT), flush=True)


if __name__ == "__main__":
    main()
