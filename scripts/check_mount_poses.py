"""Compare the gallery's atom positions with the simulation's release frames.

Run after building the native contact kernels. This is a stricter check than
the portable gallery reader. It also requires the original CAD data.
"""

from __future__ import annotations

import base64
import json
import math

import numpy as np

if __package__:
    from . import gallery_mounts as gallery
else:
    import gallery_mounts as gallery


def transform(points, theta, span, offset):
    a, b = math.cos(theta), math.sin(theta)
    return points @ np.array([[a, b, 0.0], [-b, a, 0.0], [0.0, 0.0, 1.0]]) + np.array(
        [span, 0, offset]
    )


def compare(points, expected):
    if (
        points.shape != expected.shape
        or points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
    ):
        raise ValueError("Changed rotor size")
    delta = float(np.linalg.norm(points - expected, axis=1).max())
    if not math.isfinite(delta) or delta > 1e-10:
        raise ValueError("Release differs from the simulator")
    return delta


def check():
    from scripts.workshop import common_drive as study

    data, report = gallery.bundle(gallery.read_parts())
    if (
        data != gallery.FILE.read_bytes()
        or gallery.encode(report) + b"\n" != gallery.REVIEW.read_bytes()
    ):
        raise ValueError("Changed page data")
    doc = json.loads(data[len(gallery.PREFIX) : -2])
    env = study.prepare(False)
    records = study.store.read(study.OUTPUTS["calibrate"].with_suffix(".json.gz"), study.ARCHIVE)
    coords = {
        p["key"]: np.frombuffer(base64.b64decode(p["xyz"], validate=True), "<f8").reshape(-1, 3)
        for p in doc["parts"]
    }
    rotors = {d["key"]: d for d in doc["drawings"]}
    seen = set()
    count = exact = 0
    high = 0.0
    for entry in records:
        name, i, j, panel = entry["key"]
        row = rotors[name]["groups"][i][j // 2]
        if row["position"] != j or (name, i, j) in seen:
            raise ValueError("Unexpected or repeated start")
        seen.add((name, i, j))
        span, z = doc["rigs"][i]
        mesh, src = study.fixture(env, name, j, panel, study.api.DIRECTIONS[0], span, z)
        release = entry["release"]
        if release["angle"] is None or row["output"] is None:
            raise ValueError("All registered mounts were seated")
        pose = mesh.poses(0, src["clock"] + release["angle"], span, z)
        left, right = mesh.place(pose)
        actual = mesh.contacts(pose, scale=1.0)
        original = release["field"]
        if not np.allclose(actual, original, atol=1e-10, rtol=1e-10):
            raise ValueError("Changed contact at release")
        exact += int(np.array_equal(actual, original))
        high = max(
            high,
            compare(transform(coords["S8"], row["driver"], 0.0, 0.0), left.xyz),
            compare(transform(coords[name], row["output"], span, z), right.xyz),
        )
        count += len(left.xyz) + len(right.xyz)
    if len(seen) != 1248 or count != 19_328_712:
        raise ValueError("Missing starts or atoms")
    return dict(poses=len(seen), atoms=count, maximum_A=high, identical_fields=exact)


if __name__ == "__main__":
    print(check())
