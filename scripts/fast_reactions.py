"""Check predicted support peaks at the very same poses on the training CAD rotors."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import fast_errors as audit
import full_menu as menu
import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import fast_turn as ft
from nanollm.gears import parts, turn_live

fe = audit.fe
tables = audit.tables
cf = fe.cf


def address(i, cfg):
    m, x, y, k, load, s = map(int, np.unravel_index(i, fe.SHAPE))
    mode = (*fe.NOMINAL, -1, -2, -3)[s]
    return menu.setup(cf.PAIRS[m], x + 1, y + 1, k, fe.LOADS[load], mode, cfg)


def records(archive, cfg):
    """Match each earlier proposal to the requested nominal setting and its errors."""
    items = []
    moves = {}
    for block in archive.batches("episodes", "train"):
        rows = block.to_pylist()
        q = [fe.encoding.parse(r["prompt"]) for r in rows]
        positions = fe.indices(q)
        for i, r in enumerate(rows):
            for proposal in r["proposals"]:
                j = fe.ta.CODES.index(proposal["code"])
                for v, t in enumerate(proposal["trials"]):
                    idx = int(positions[i, j, v])
                    if idx not in moves:
                        moves[idx] = address(idx, cfg)
                    if (
                        moves[idx].token != t["token"]
                        or t["condition"] != fe.ta.CASES[v]
                        or r["mesh"] != q[i].mesh
                        or r["support_nn"] != q[i].support
                    ):
                        raise ValueError("Wrong stress or mounting")
                    items.append(
                        (
                            idx,
                            q[i].mesh,
                            t["condition"],
                            q[i].support,
                            t["admissible"],
                            t["delivery"],
                        )
                    )
    if len(items) != 96000 or len(moves) != 27724:
        raise ValueError("Incomplete development panel")
    return tuple(np.asarray(v) for v in zip(*items, strict=True)), moves


def screen_for(data, params, cmd, ix):
    _, u, v, _, _, k = map(int, np.unravel_index(ix, fe.SHAPE))
    if k in (2, 3):
        spans = cf.spans(cmd.mesh)
        # Recover the two-decimal shifts before adding them to the integer grid.
        ds = round(float(cmd.span - spans[u + 1]), 2)
        dz = round(float(cmd.axial - cf.AXIAL[v + 1]), 2)
        z = ft.mix(data, u + 1 + ds / cf.spacing(cmd.mesh), v + 1 + dz)
        d = float(np.clip(cmd.span, spans[0], spans[-1]))
        return ft.Screen(params, d, z, scale=cmd.scale)
    return ft.Screen(params, cmd.span, data[u + 1, v + 1])


def force_at(pair, rows):
    """Compare at the predicted maximum. Return all components in nN."""
    if not rows:
        return []
    scales = {cmd.scale for _, cmd, _ in rows}
    if len(scales) != 1:
        raise ValueError("Mixed contact widths")
    z = np.asarray([[out[14], cmd.clock + out[15], cmd.span, cmd.axial] for _, cmd, out in rows])
    values = pair.contacts(pair.poses(*z.T), scale=scales.pop())
    return [
        (idx, r[1:4] * ft.EV_PER_ANGSTROM_TO_NN)
        for (idx, _, _), r in zip(rows, values, strict=True)
    ]


def replay(snapshot, result, moves):
    nominal = result.data.reshape(-1, 9)
    fine = np.full_like(nominal, np.nan)
    forces = np.full((len(nominal), 2, 3), np.nan)
    info = json.loads(tables.source.REPORT.read_bytes())
    count = 0
    evaluations = 0
    for mesh, k, raw in tables.scans(snapshot, "train", info["cad"]):
        group = defaultdict(list)
        for idx, cmd in moves.items():
            if (cmd.mesh, cmd.clock) == (mesh, k):
                group[cmd.scale].append((idx, cmd))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            turn_live.setup(root, mesh)
            pair = parts.Mesh.parse(mesh, root / parts.REFERENCE)
            params = ft.Pair.read(pair)
            for values in group.values():
                poses = []
                for idx, cmd in values:
                    f = screen_for(raw, params, cmd, idx)
                    obs = f.drive(cmd.load, cmd.pitch, cold=cmd.cold)
                    if not np.array_equal(nominal[idx], np.round(np.r_[obs[0], obs[2:10]], 6)):
                        raise ValueError(f"Different 512-step reading {idx}")
                    twin = f.drive(cmd.load, cmd.pitch, cold=cmd.cold, ticks=2 * ft.TICKS)
                    fine[idx] = np.round(np.r_[twin[0], twin[2:10]], 6)
                    count += 1
                    if not obs[0]:
                        continue
                    _, motor, output, radial, axial, _ = f.inspect(obs[None, 14:16])[0]
                    force = (
                        np.array([radial, (motor - output) / f.span, axial])
                        * ft.EV_PER_ANGSTROM_TO_NN
                    )
                    if not np.isclose(np.linalg.norm(force), obs[6], atol=1e-9, rtol=1e-12):
                        raise ValueError("Different reaction peak")
                    forces[idx, 0] = force
                    poses.append((idx, cmd, obs))
                for idx, direct in force_at(pair, poses):
                    forces[idx, 1] = direct
                    evaluations += 1
        print(mesh, k, count, evaluations, flush=True)
    if count != len(moves) or evaluations != sum(nominal[i, 0] != 0 for i in moves):
        raise ValueError("Missing peak")
    return np.round(forces, 6), fine


def summary(index, limits, truth, delivery, nominal, fine, forces):
    z = nominal[index]
    twin = fine[index]
    if not np.isfinite(twin).all():
        raise ValueError("Missing refined estimate")
    status, _, _, phase, ratio, peak, gap, error, work = z.T
    p = fe.passed(z, limits)
    q = fe.passed(twin, limits)
    done = status == 3
    fail = dict(
        unseated=status == 0,
        collision=status == 1,
        slipped=status == 2,
        power=done & ((work > 1 + 2 * error + 1.0e-8) | (error > 0.005)),
        support=done & (peak > limits),
        clearance=done & (gap < 0.68),
        ratio=done & (np.abs(ratio - 1) > 0.05),
        phase=done & (phase > 0.30),
    )
    if not np.array_equal(~np.logical_or.reduce(list(fail.values())), p):
        raise ValueError("Missing failure reason")
    mask = truth & fail["support"]
    observed = forces[index[mask]]
    a, b = np.linalg.norm(observed, axis=-1).T
    if not np.isfinite(observed).all() or not np.allclose(a, peak[mask], rtol=1e-6, atol=2.0e-6):
        raise ValueError("Peak mismatch")

    def median(x):
        return float(np.median(x)) if x.size else None

    only = truth & ~p & ~np.logical_or.reduce([v for k, v in fail.items() if k != "support"])
    return dict(
        trials=len(p),
        direct_passes=int(truth.sum()),
        coarse=audit.errors(p, work * p, truth, delivery),
        refined=audit.errors(q, twin[:, -1] * q, truth, delivery),
        n_changed=int((p != q).sum()),
        failures_on_actual_passes={k: int((truth & v).sum()) for k, v in fail.items()},
        support=dict(
            sole=int(only.sum()),
            at_peak=len(observed),
            cad_under_limit=int((b <= limits[mask]).sum()),
            median_estimate_nn=median(a),
            median_cad_nn=median(b),
            median_difference_nn=median(a - b),
            median_absolute_error_nn={
                k: median(np.abs(observed[:, 0, i] - observed[:, 1, i]))
                for i, k in enumerate(("radial", "transverse", "axial"))
            },
        ),
    )


def run(a):
    if any(a.out.resolve().is_relative_to(p.resolve()) for p in (a.training, a.snapshot)):
        raise ValueError("Use a separate output path")
    if a.out.exists() and not a.verify:
        raise FileExistsError("Use a fresh path or --verify")
    cfg = menu.settings()[1]
    grid = tables.read()
    source = Snapshot(a.training, sha256=audit.TRAIN)
    snapshot = Snapshot(a.snapshot, sha256=tables.settings()["parent"])
    (index, meshes, conditions, limits, truth, delivery), moves = records(source, cfg)
    forces, fine = replay(snapshot, grid, moves)

    def group(yes):
        return summary(
            index[yes],
            limits[yes],
            truth[yes],
            delivery[yes],
            grid.data.reshape(-1, 9),
            fine,
            forces,
        )

    doc = dict(
        approximate=digest(tables.RECEIPT),
        source=audit.TRAIN,
        code=digest(Path(__file__)),
        error=digest(Path(audit.__file__)),
        ticks=[ft.TICKS, ft.TICKS * 2],
        motions=len(moves),
        poses=int(np.isfinite(forces[:, 1, 0]).sum()),
        total=group(slice(None)),
        mesh={str(k): group(meshes == k) for k in sorted(set(meshes))},
        case={k: group(conditions == k) for k in fe.ta.CASES},
    )
    if not a.verify:
        atomic_json(a.out, doc)
    if doc != json.loads(a.out.read_bytes()):
        raise ValueError("Different diagnostic")
    print(doc["total"]["support"], digest(a.out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=Path("artifacts/experiments/cycle-play"))
    p.add_argument("--snapshot", type=Path, default=tables.source.ROOT)
    p.add_argument("--out", type=Path, default=Path("reports/fast-reactions.json"))
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
