"""Verify printed candidate coordinates against the independently indexed mechanical schedule."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import coordinate_inputs as coordinate
from nanollm.gears import turn_arrays as ta

menu = store.menu
panel = menu.panel
CONFIG = menu.CONFIG.with_name("placement-coordinates.json")
AUDIT = "placement-coordinates.json"


def settings():
    cfg = panel.read(CONFIG)
    prior = store.settings()
    opt = cfg["optimization"]
    if (
        cfg["policy"] != digest(store.POLICY)
        or cfg["schedule"] != prior["schedule"]
        or cfg["seeds"] != prior["seeds"]
        or opt["batch"] != prior["batch"]
        or any(opt[k] != prior["rl"][k] for k in ("kl", "entropy", "group", "current", "epochs"))
    ):
        raise ValueError("Changed schedule or budget")
    return cfg


def verify(row):
    obs = coordinate.parse(row["prompt"])
    b = menu.rt.MovingBrief(**json.loads(row["details"]))
    target = menu.rt.Grid(menu.geometry(b.mesh), 0)
    x, y, z = b.points.T
    geometry = np.stack((target.span[x], menu.AXIAL[y], np.take(menu.CLOCKS, z)), axis=1)
    error = float(np.max(np.abs(geometry - obs.poses)))
    if (
        error > 1e-9
        or ta.fingerprint(row["prompt"]) != row["id"]
        or b.mesh != row["mesh"]
        or obs.mesh != b.mesh
        or b.trial != "220"
        or obs.pitch != b.pitch
        or obs.load != b.load
        or obs.support != b.support
        or coordinate.REQUESTS.index(obs.goal) != ("delivery", "tracking", "reaction").index(b.goal)
    ):
        raise ValueError("Question no longer describes the simulated actions")
    return obs, error


def inspect(rows):
    meshes = defaultdict(list)
    errors = []
    for r in rows:
        q, error = verify(r)
        meshes[q.mesh].append(q.poses)
        errors.append(error)
    detail = {}
    for name, v in meshes.items():
        x = np.round(np.stack(v), 6)
        labels, indices = np.unique(x.reshape(-1, 3), axis=0, return_inverse=True)
        seen = np.zeros((len(labels), ta.N), bool)
        seen[indices.reshape(len(x), ta.N), np.arange(ta.N)] = True
        index = ta.CODES.index("102")
        width = seen.sum(0)
        detail[name] = dict(
            requests=len(v),
            placements=x.shape[0] * x.shape[1],
            poses=len(labels),
            codes_per_pose={str(k): v for k, v in sorted(Counter(seen.sum(1)).items())},
            poses_per_code=width.tolist(),
            code_102=dict(
                poses=int(width[index]),
                span_angstrom=[float(x[:, index, 0].min()), float(x[:, index, 0].max())],
                axial_angstrom=[int(x[:, index, 1].min()), int(x[:, index, 1].max())],
            ),
        )
    return dict(
        requests=len(rows), placements=len(rows) * ta.N, max_error=max(errors), meshes=detail
    )


def audit(root):
    settings()
    info = store.report(root, "states")
    if digest(root / "states.json") != digest(menu.REPORTS / "full-states.json"):
        raise ValueError("Different prompt sources")
    roles = {}
    for role in ta.ROLES:
        entry = info["roles"][role]["prompts"]
        records = store.load(root, role, "prompts", entry).to_pylist()
        roles[role] = inspect(records)
    return dict(
        config=digest(CONFIG),
        code=digest(Path(coordinate.__file__)),
        script=digest(Path(__file__)),
        states=digest(root / "states.json"),
        requests=sum(x["requests"] for x in roles.values()),
        placements=sum(x["placements"] for x in roles.values()),
        roles=roles,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--out", type=Path, default=menu.REPORTS / AUDIT)
    a = p.parse_args()
    result = audit(a.cache)
    panel.source.write_once(a.out, result)
    print(result["requests"], result["placements"], digest(a.out))
