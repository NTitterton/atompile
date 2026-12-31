"""Collect exact samples of all fine alignment runs for the offline gallery."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.parts import rotate

if __package__:
    from . import angle_tolerance as study
    from . import gallery as atlas
    from . import gallery_repairs as trades
else:
    import angle_tolerance as study
    import gallery as atlas
    import gallery_repairs as trades

api, encode, sha = study.api, study.encode, study.hash_of
RULE = Path("configs/gallery-alignment.json")
PIN = "6b14729fc6e0b71a6467f1036099e15bf045bfa935bda94a6d1ab16a3e3bf053"
PANEL = "1.25fs"
COUNT = 448
LENGTH = 537600
DT = 0.00125
STRIDE = 2800
BIAS = math.pi + math.tau / 16 * 5.5
OUT = Path("site/launches.js")
RECEIPT = Path("reports/gallery-alignment.json")
PREFIX = b"window.nanoAlignment = "
MAX_CLIP = 39000
MAX_BYTES = 14500000


def settings():
    data = study.op.cycles.s.validate(RULE, PIN)
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in data["sources"].items()):
        raise ValueError("Different rendering or integration input")
    if (
        tuple(data["drawings"]) != api.NAMES
        or tuple(data["directions"]) != api.COLD
        or tuple(data["methods"]) != tuple(api.ANGLES)
        or data["positions"] != api.POS
        or data["windows"] != api.WINDOWS
        or data["window_ps"] != api.TIME
        or data["step_fs"] != DT * 1000
        or data["stride"] != STRIDE
        or data["clips"] != COUNT
        or LENGTH * DT != api.TIME
        or LENGTH % STRIDE
    ):
        raise ValueError("Different rotation or sampling plan")
    return data


def existing(file, prefix):
    value = file.read_bytes()
    if not value.startswith(prefix) or not value.endswith(b";\n"):
        raise ValueError("Not a recorded drawing")
    return json.loads(value[len(prefix) : -2])


def geometry(inputs):
    """Require the same XYZ, elements and bonds as in the existing gallery."""
    first = existing(atlas.OUT, atlas.PREFIX.encode())
    other = existing(trades.OUTPUT, trades.PREFIX)
    z = b""
    xyz = b""
    for model in (first, other):
        if len(z) != model.get("base", 0):
            raise ValueError("Different site table")
        z += base64.b64decode(model["z"], validate=True)
        xyz += base64.b64decode(model["xyz"], validate=True)
        if len(xyz) != 24 * len(z):
            raise ValueError("Invalid XYZ length")
    sites = {(atom, xyz[24 * i : 24 * i + 24]): i for i, atom in enumerate(z)}
    if len(sites) != len(z):
        raise ValueError("Nonunique coordinates")
    records = {}
    for name in api.NAMES:
        mesh = inputs.meshes[name]
        parts = mesh.place(mesh.poses(0, 5, 81.5, -5.75))
        saved = (first["designs"] | other["designs"])[name]
        for atoms, rotor, ref in zip(
            parts, (mesh.driver, mesh.follower), (first["driver"], saved["follower"]), strict=True
        ):
            if atlas.part(sites, atoms.xyz, atoms.numbers, rotor.bonds) != ref or len(sites) != len(
                z
            ):
                raise ValueError("Reference geometry does not match the simulation")
        if saved["mass_mDa"] != inputs.record["drawings"][name]["mass_mDa"]:
            raise ValueError("Mismatched drawing mass")
        records[name] = dict(
            mass_mDa=saved["mass_mDa"], atoms=first["driver"]["atoms"] + saved["follower"]["atoms"]
        )
    return records


def frame(row, j):
    """Rotations are relative to the exported reference XYZ, positive about +z."""
    start, _, _ = study.motion.indices(j)
    return [row[0], row[1] + math.tau / 8 * start, row[2] - BIAS, api.force(row)]


def check_rotation(mesh, base, j, source, point):
    """Cross-check all atoms by applying each rotation independently."""
    tooth, _, clock = study.motion.indices(j)
    if source["clock"] != clock or source["request"]["start"] != tooth or source["dt_ps"] != DT:
        raise ValueError("Unexpected shaft setting")
    a, b = base.place(base.poses(0, 5, 81.5, -5.75))
    c, d = mesh.place((point[1], point[2], 81.5, -5.75))
    _, alpha, beta, _ = frame(point, j)
    offset = np.array([81.5, 0.0, 0.0])
    for x, y in [(rotate(a.xyz, alpha), c.xyz), (offset + rotate(b.xyz - offset, beta), d.xyz)]:
        if not np.allclose(x, y, atol=1e-11, rtol=0):
            raise ValueError("Rotating the gallery coordinates changed atomic positions")


def indices(row):
    steps = 0
    points = set()
    for block in row["intervals"]:
        n = block["result"]["steps"]
        if not 1 <= n <= LENGTH or steps % LENGTH:
            raise ValueError("Invalid interval length")
        i = round(block["peak"][0] / DT)
        if not steps <= i <= steps + n:
            raise ValueError("Peak outside its window")
        steps += n
        points.update((i, steps))
    if not 0 < steps <= LENGTH * api.WINDOWS:
        raise ValueError("Wrong number of steps")
    return sorted(points.union(range(0, steps + 1, STRIDE)))


def validate_frames(values, row, j):
    take = indices(row)
    if (
        values.shape != (len(take), 4)
        or not np.isfinite(values).all()
        or np.min(values[:, 3]) < 0
        or not np.allclose(values[:, 0], np.asarray(take) * DT, rtol=0, atol=1e-9)
    ):
        raise ValueError("Changed times or support samples")
    controls = [row["initial"]]
    for block in row["intervals"]:
        controls.extend([block["end"], block["peak"]])
        start = round((block["end"][0] - block["result"]["elapsed_ps"]) / DT)
        stop = round(block["end"][0] / DT)
        left, right = np.searchsorted(take, [start, stop])
        peak = max(values[left : right + 1, 3])
        api.close(float(peak), block["result"]["peak_reaction_nn"])
    for point in controls:
        if list(values[take.index(round(point[0] / DT))]) != frame(point, j):
            raise ValueError("Different peak or endpoint")
    return values


def pack(trace, row, j):
    steps = indices(row)
    if (
        trace.shape != (steps[-1] + 1, 14)
        or trace.dtype != np.float64
        or hashlib.sha256(np.ascontiguousarray(trace, dtype="<f8")).hexdigest() != row["trace"]
    ):
        raise ValueError("Trajectory differs from both earlier passes")
    a = np.asarray([frame(trace[i].tolist(), j) for i in steps], dtype="<f8")
    validate_frames(a, row, j)
    return base64.b64encode(a.tobytes()).decode("ascii")


def unpack(raw, row, j):
    values = np.frombuffer(base64.b64decode(raw, validate=True), dtype="<f8").reshape(-1, 4)
    return validate_frames(values, row, j)


def panel(pinned, simulate):
    settings()
    doc = study.op.cycles.s.validate(study.OUT, pinned)
    inputs, expected, choices, paths, identity = study.prepare(simulate)
    if digest(study.RAW) != doc["archive"]:
        raise ValueError("Changed angle measurements")
    obj = study.store.read(study.RAW, study.store.LIMIT)
    if (
        sha(obj) != doc["payload"]
        or set(obj) != {"paths", "groups"}
        or sha(obj["paths"]) != sha(paths)
    ):
        raise ValueError("Different setup or trial records")
    results = study.evaluate(obj["groups"], inputs, expected, choices)
    if encode(doc) != encode(
        dict(**identity, archive=doc["archive"], payload=doc["payload"], **results)
    ):
        raise ValueError("Changed reference grade")
    groups = {tuple(group["key"]): group["rows"] for group in obj["groups"]}
    base = dict(
        version="gallery-alignment-1",
        protocol=PIN,
        source=pinned,
        archive=doc["archive"],
        script=digest(Path(__file__)),
        drawings=geometry(inputs),
    )
    return base, inputs, choices, expected, groups


def cases():
    keys = [
        (*k, method) for k in study.jobs(study.PHASES[0]) if k[2] == PANEL for method in api.ANGLES
    ]
    if len(keys) != len(set(keys)) or len(keys) != COUNT:
        raise ValueError("Incomplete panel")
    return keys


def location(root, key):
    return root / ("-".join(map(str, key)) + ".json.gz")


def prepared(inputs, expected, group):
    name, j, step, _ = group
    rig, case = study.seats.request(inputs, group)
    source = expected[group]["unloaded"]["result"]
    mode = study.f.mode(step)
    study.f.rows.check(rig, case, mode, "torque", source)
    pair, mount, req = study.f.rows.setup(rig, case, mode)
    mesh, *_ = study.f.rows.duty.prepare(pair, mount, req)
    return mesh, source


def load_clip(root, pin, key, row):
    data = study.store.read(location(root, key), MAX_CLIP)
    if data != dict(id=pin, key=list(key), trace=row["trace"], frames=data["frames"]):
        raise ValueError("Sampled from a different launch")
    unpack(data["frames"], row, key[1])
    return data["frames"]


def capture(args, state):
    base, inputs, choices, expected, groups = state
    root = args.root
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("Unexpected capture location")
    study.f.budget(root, args.reserve_gb, COUNT * MAX_CLIP + 8000000)
    pin = sha(base)

    def visit(key):
        name, j, _, _, method = key
        row = groups[key[:4]][method]
        target = location(root, key)
        if not target.exists():
            mesh, source = prepared(inputs, expected, key[:4])
            angle = choices[name, j][method][0]
            check_rotation(mesh, inputs.meshes[name], j, source, row["initial"])
            trace = study.solver.integrate(mesh, source, angle)
            frames = pack(trace, row, j)
            check_rotation(mesh, inputs.meshes[name], j, source, trace[-1])
            del trace
            study.f.budget(root, args.reserve_gb, MAX_CLIP * (args.workers + 1))
            study.store.save(
                target, dict(id=pin, key=list(key), trace=row["trace"], frames=frames), MAX_CLIP
            )
        load_clip(root, pin, key, row)
        return sum(window["result"]["steps"] for window in row["intervals"])

    with ThreadPoolExecutor(args.workers) as pool:
        total = 0
        for i, n in enumerate(pool.map(visit, cases()), 1):
            total += n
            if i % 16 == 0:
                print("reconstructed", i, "of", COUNT, "runs", total, "steps", flush=True)


def summary(point, grade):
    peak = point["peak"]
    m = point["result"]
    return dict(
        ok=grade["ok"],
        reasons=grade["rejected"],
        status=grade["status"],
        peak_ps=peak[0],
        peak_nN=api.force(peak),
        end_ps=point["end"][0],
        mean_torque_pN_nm=grade["mean_torque_pN_nm"],
        supply_eV=grade["supply_eV"],
        turns=m["follower_turns"],
        speed=m["late_throughput"],
    )


def trials(state, images):
    base, inputs, choices, expected, groups = state
    records = []
    for key in cases():
        name, j, step, d, method = key
        angle, field, prep = choices[name, j][method]
        grades = {}
        for dt in api.PANELS:
            case = name, j, dt, d
            row = groups[case][method]
            prior = expected[case]
            check = api.check(
                prior["unloaded"]["result"],
                angle,
                field,
                prep,
                row,
                inputs.meshes[name].follower.inertia,
                prior.get(method),
            )
            grades[dt] = dict(
                trace=row["trace"],
                windows=[summary(w, g) for w, g in zip(row["intervals"], check, strict=True)],
                passed=api.passed(check, api.WINDOWS),
            )
        data = images.get(key)
        unpack(data, groups[key[:4]][method], j)
        records.append(
            dict(
                drawing=name,
                position=j,
                direction=d,
                setting=method,
                phase_deg=api.DEGREES * angle,
                shift_deg=api.DEGREES * (angle - choices[name, j]["unloaded"][0]),
                setup_eV=prep["extra_eV"],
                passed=all(doc["passed"] for doc in grades.values()),
                grades=grades,
                frames=data,
            )
        )
    if len(images) != COUNT:
        raise ValueError("Unexpected number of launch samples")
    return dict(
        **base,
        columns=["time_ps", "input_rad", "output_rad", "support_nN"],
        stride_ps=STRIDE * DT,
        step_fs=DT * 1000,
        runs=records,
    )


def public_frames(data):
    keys = cases()
    if len(data["runs"]) != len(keys):
        raise ValueError("Missing alignment records")
    return {k: r["frames"] for k, r in zip(keys, data["runs"], strict=True)}


def write(mode, state, root, reserve):
    base, _, _, _, groups = state
    create = mode == "record"
    if mode == "check":
        if OUT.is_symlink() or OUT.stat().st_size > MAX_BYTES:
            raise ValueError("Unexpected output")
        images = public_frames(existing(OUT, PREFIX))
    else:
        if root.is_symlink() or set(root.iterdir()) != {location(root, k) for k in cases()}:
            raise ValueError("Incomplete replay files")
        pin = sha(base)
        images = {k: load_clip(root, pin, k, groups[k[:4]][k[-1]]) for k in cases()}
    data = trials(state, images)
    value = PREFIX + encode(data).rstrip(b"\n") + b";\n"
    if b"<" in value or len(value) > MAX_BYTES:
        raise ValueError("Invalid launch table")
    if create:
        study.f.budget(OUT.parent, reserve, len(value) + 2000000)
    study.op.write_once(OUT, value, not create)
    counts = {k: len(indices(groups[k[:4]][k[-1]])) for k in cases()}
    note = dict(
        **base,
        sha256=digest(OUT),
        bytes=len(value),
        runs=len(counts),
        samples=sum(counts.values()),
        frames=sha(list(images.values())),
        stride_ps=STRIDE * DT,
    )
    study.op.write_once(RECEIPT, encode(note), not create)
    print(
        digest(RECEIPT), note["bytes"], "bytes", len(counts), "launches", note["samples"], "samples"
    )


def controls():
    settings()
    inputs, expected, _, _, _ = study.prepare(False)
    print(geometry(inputs), flush=True)
    count = 0
    for key in study.jobs(study.PHASES[0]):
        if key[2] != PANEL:
            continue
        name, j = key[:2]
        mesh, source = prepared(inputs, expected, key)
        phase = source["initial_phase_teeth"]
        point = [
            0.0,
            0.0,
            math.pi + math.tau / 16 * (source["clock"] + 0.5 + phase),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            phase,
        ]
        check_rotation(mesh, inputs.meshes[name], j, source, point)
        count += 1
    if count != 64:
        raise ValueError("Missing starting rotations")
    print(count, "starting rotations", len(cases()), "launches", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("controls", "capture", "record", "verify", "check"))
    p.add_argument("--report")
    p.add_argument("--root", type=Path, default=Path("runs/gallery-alignment"))
    p.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    args = p.parse_args()
    if args.mode == "controls":
        controls()
        return
    if not args.report:
        p.error("Provide the published angle report SHA-256")
    state = panel(args.report, args.mode == "capture")
    if args.mode == "capture":
        capture(args, state)
    else:
        write(args.mode, state, args.root, args.reserve_gb)


if __name__ == "__main__":
    main()
