"""Evaluate the complete local and Cartesian action menus before any LM scoring."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cluster_energy as qm
import numpy as np

from nanollm import local_axes as axes


def compute(folder, out):
    src = folder / "inputs"
    manifest = json.loads((src / "index.json").read_bytes())
    cfg = qm.config(SimpleNamespace(method="xtb"))
    files = (Path(__file__), Path(qm.__file__), Path(axes.__file__))
    code = {f.name: qm.digest(f) for f in files}
    out.mkdir(exist_ok=True, parents=True)
    for name, sha in sorted(manifest["files"].items()):
        if "-2-" not in name:
            continue
        tick = time.monotonic()
        path = src / (name + ".json")
        if sha != qm.digest(path):
            raise ValueError("Fragment changed")
        data = json.loads(path.read_bytes())
        atoms = data["topology"]
        xyz = np.array(data["coordinates_angstrom"])
        z = np.array(atoms["numbers"], dtype=np.int32)
        if (
            z.shape != (57,)
            or xyz.shape != (57, 3)
            or list(sorted(np.unique(z))) != [1, 6]
            or z.sum() != 192
            or len(atoms["source"]) != 32
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Expected a capped C27H30 contact")
        recipe = dict(code=code, method=cfg, input=sha, steps=list(axes.STEPS), fragment=name)
        dest = out / (name + ".json")
        if dest.exists():
            if json.loads(dest.read_bytes())["recipe"] != recipe:
                raise ValueError("Changed energy scan")
            continue
        baseline, grad = qm.single_xtb(z, xyz, cfg, True)
        energy = baseline["energy_ev"]
        original = json.loads((folder / "xtb" / path.name).read_bytes())
        if (
            original["recipe"]["source"] != sha
            or abs(original["energy_ev"] - energy) > 1e-7
            or not np.allclose(grad, original["forces_ev_a"], atol=1e-6, rtol=0)
        ):
            raise ValueError("Changed reference energy or gradient")
        choices = []
        for i, site in enumerate(atoms["source"]):
            frame = axes.isolated(xyz, i)
            if frame is None:
                raise ValueError("Ambiguous native environment")
            for orientation, moves in [("file", axes.SIGNED), ("local", frame.moves)]:
                for step in axes.STEPS:
                    change = []
                    for vec in moves:
                        x = xyz.copy()
                        x[i] += vec * step
                        if np.min(np.delete(np.linalg.norm(x - x[i], axis=1), i)) < 0.8:
                            raise ValueError("Excessive displacement")
                        sample, _ = qm.single_xtb(z, x, cfg, False)
                        change.append(sample["energy_ev"] - energy)
                    choices.append(
                        dict(
                            center=i,
                            source_site=site,
                            frame=orientation,
                            step_angstrom=step,
                            directions=moves.tolist(),
                            change_ev=change,
                        )
                    )
            if i % 8 == 7:
                print(name, i + 1, "of 32", round(time.monotonic() - tick, 2), "s", flush=True)
        result = dict(
            recipe=recipe,
            origin_ev=energy,
            choices=choices,
            seconds=round(time.monotonic() - tick, 3),
        )
        tmp = dest.with_suffix(".partial")
        tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--out", type=Path, default=Path("runs/steps"))
    args = p.parse_args()
    compute(args.root, args.out)
