"""Choose an upper follower register from the torque at fixed tracking errors."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import bidirectional as previous
import numpy as np
from scipy.spatial import cKDTree

from atompile.fetch import digest
from nanollm.gears import indexing
from nanollm.mechanics import EV_TO_PN_NM

base = previous.base
PLAN = Path("configs/tooth-index.json")
PIN = "3a3b8a261e591c504805a0ac3229b92a3bb1d4ebca3d8c662e5df040f1fd19fa"
OUTPUT = Path("reports/tooth-static.json")


def settings():
    if digest(PLAN) != PIN:
        raise ValueError("Changed indexing protocol")
    cfg = base.read(PLAN)
    earlier = previous.settings()
    if (
        earlier["reference"] != ["parallel", cfg["span"], cfg["height"], cfg["stagger"], 0]
        or any(
            cfg[k] != earlier[k]
            for k in (
                "base",
                "snapshot",
                "program",
                "wheel",
                "feedback",
                "support",
                "support_limit_nn",
                "gain",
                "pitch_ps",
                "loads",
                "mount",
            )
        )
        or cfg["reference"] != [0]
        or cfg["registers"] != 32
        or cfg["starts"] != list(range(8))
        or cfg["duration"]["dt_ps"] != cfg["test"]["dt_ps"]
        or cfg["duration"]["indices"] != cfg["starts"]
    ):
        raise ValueError("Unmatched reference design")
    return cfg


def mismatch(rotor, k):
    """Distance to the nearest site of the same element in the original rotor."""
    xyz = rotor.atoms.xyz
    z = rotor.atoms.numbers
    radius = np.hypot(xyz[:, 0], xyz[:, 1])
    chosen = radius >= radius.max() - 11.0
    shifted = indexing.rotate(xyz[chosen], k * rotor.period)
    distances = np.empty(len(shifted))
    for element in np.unique(z[chosen]):
        tree = cKDTree(xyz[z == element])
        ids = z[chosen] == element
        distances[ids] = tree.query(shifted[ids], workers=1)[0]
    return dict(
        index=k,
        rim=len(shifted),
        above_tenth=int(np.sum(distances > 0.1)),
        median_angstrom=round(float(np.median(distances)), 8),
        maximum_angstrom=round(float(distances.max()), 8),
    )


def ranking(q):
    if (
        len(q) != 32
        or [v["index"] for v in q] != list(range(32))
        or any(
            len(v["restoring_pn_nm"]) != 2 or not all(map(math.isfinite, v["restoring_pn_nm"]))
            for v in q
        )
    ):
        raise ValueError("Missing signed torques")
    return sorted(
        range(32), key=lambda i: (-min(q[i]["restoring_pn_nm"]), -sum(q[i]["restoring_pn_nm"]), i)
    )


def identities():
    return {
        p.name: digest(p)
        for p in (Path(__file__), Path(indexing.__file__), Path(indexing.stack.__file__))
    }


def run(cfg, bench):
    mesh = bench.meshes[cfg["program"]]
    if (mesh.driver.teeth, mesh.follower.teeth) != (8, 32):
        raise ValueError("Wrong tooth counts")
    s = cfg["static"]
    n = mesh.follower.teeth * s["steps_per_pitch"]
    q = np.arange(n) / s["steps_per_pitch"]
    sign = np.array([[-1], [1]])
    poses = mesh.poses(q, sign * s["phase"], cfg["span"], cfg["height"])
    # Re-use the unchanged lower contacts. The upper rotors carry the
    # stagger on opposite sides. Only the upper output advances k teeth.
    bottom = mesh.contacts(poses)
    table = []
    for k in range(cfg["registers"]):
        tracks = indexing.IndexedTracks(k, cfg["height"], cfg["stagger"])
        up = poses + np.array(
            [tracks.stagger * mesh.driver.period, tracks.rotation(mesh), 0.0, -2 * tracks.height]
        )
        upper = mesh.contacts(up)
        gap = np.minimum(bottom[..., 7], upper[..., 7])
        both = bottom[..., 5] + upper[..., 5]
        torque = -sign * both * EV_TO_PN_NM
        if torque.shape != (2, n) or not np.isfinite(torque).all():
            raise ValueError("Nonfinite torque")
        values = np.quantile(torque, s["quantile"], axis=1, method="linear")
        # Compare the full assembly and sums at lows and near typical contacts.
        ids = np.unique(np.r_[torque.argmin(1), 0, n // 3, 2 * n // 3])
        subset = poses[:, ids, :]
        direct = tracks.assemble(mesh).contacts(subset)
        isolate = tracks.independent(mesh, subset)
        if not np.allclose(direct, isolate, rtol=1e-9, atol=1e-8) or not np.allclose(
            direct[..., 5], both[:, ids], rtol=1e-9, atol=1e-8
        ):
            raise ValueError("Different torque on the assembled gears")
        table.append(
            dict(
                index=k,
                restoring_pn_nm=values.round(6).tolist(),
                minimum_at_pitch=q[torque.argmin(1)].tolist(),
                nonpositive=(torque <= 0).sum(1).tolist(),
                below_062=(gap < 0.62).sum(1).tolist(),
                below_068=(gap < 0.68).sum(1).tolist(),
                nonpositive_below_062=((torque <= 0) & (gap < 0.62)).sum(1).tolist(),
                poses_checked=int(direct[..., 0].size),
            )
        )
        print(k, table[-1]["restoring_pn_nm"], flush=True)
    order = ranking(table)
    return dict(
        protocol=PIN,
        implementation=identities(),
        selection=order[0],
        ranking=order,
        source=[mesh.driver.origin, mesh.follower.origin],
        phase_teeth=(s["phase"] * sign[:, 0]).tolist(),
        poses=2 * n * len(table),
        results=table,
        output_rim=[mismatch(mesh.follower, k) for k in sorted({0, 1, 16, order[0]})],
    )


def check(doc):
    order = ranking(doc["results"])
    if (
        doc["protocol"] != PIN
        or doc["implementation"] != identities()
        or doc["ranking"] != order
        or doc["selection"] != order[0]
        or doc["poses"] != 65536
        or doc["phase_teeth"] != [-0.30, 0.30]
    ):
        raise ValueError("Changed static selection")
    return order[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=previous.fb.SNAPSHOT)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cfg = settings()
    bench = base.drive.fw.Bench(a.snapshot, cfg["snapshot"])
    result = run(cfg, bench)
    if not a.verify:
        base.drive.store(a.out, result)
    archived = base.read(a.out)
    if a.verify:
        for saved, new in zip(archived["results"], result["results"], strict=True):
            if not np.allclose(
                saved["restoring_pn_nm"], new["restoring_pn_nm"], rtol=1e-8, atol=1e-6
            ):
                raise ValueError("Different static torque")
            new["restoring_pn_nm"] = saved["restoring_pn_nm"]
    if archived != result:
        raise ValueError("Different static observations")
    print("Index", check(result), "digest", digest(a.out))
