"""Propose one constrained displacement. Replay an exact observation or use an adapter."""

from __future__ import annotations

import json
import math

import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.records import SYMBOLS
from atompile.tasks import fingerprint
from nanollm import local_axes as axes
from nanollm import sites
from nanollm.replay import fingerprint as checksum


def describe(frame, center, method):
    z, xyz = sites.read_xyz(frame)
    sites.prepare(z, xyz, center, "force", method=method)
    local = axes.isolated(xyz, center)
    if local is None:
        raise ValueError("No unique local frame, use a Cartesian query for this site")
    labels = [SYMBOLS[j] for j in z]
    text = local.render(labels[center], labels, method)
    return labels, xyz, local, text


def recorded(path, sha, center, prompt, step):
    archive = json.loads(path.read_bytes())
    data = archive["data"]
    if checksum(data) != archive["sha256"] or data["format"] != "local-contact-v1":
        raise ValueError("Changed contact recording")
    hits = [
        row
        for row in data["responses"]
        if row["frame"] == sha and row["center"] == center and row["id"] == fingerprint(prompt)
    ]
    if len(hits) != 1:
        raise ValueError("The recording has no unique response for this frame, site and method")
    row = hits[0]
    probs = row["probability"]
    energy = row["energy_ev"][str(step)]
    if (
        len(probs) != 6
        or not all(p >= 0 for p in probs)
        or not abs(sum(probs) - 1) < 1e-6
        or not 0 <= row["legal_mass"] <= 1.00000001
        or len(energy) != 6
        or not all(math.isfinite(x) for x in energy)
        or row["choice"] != axes.ACTIONS[int(np.argmax(probs))]
    ):
        raise ValueError("Invalid response or measured displacement")
    return dict(
        source="recording",
        policy=data["policy"],
        adapter_sha256=data["adapter_sha256"],
        legal_mass=row["legal_mass"],
        conditional=dict(zip(axes.ACTIONS, probs, strict=True)),
        gfn2_xtb_delta_ev=dict(zip(axes.ACTIONS, energy, strict=True)),
    )


def model_reply(folder, prompt):
    from nanollm.posttrain.inference import Designer

    manifest = folder / "designer.json"
    selection = json.loads(manifest.read_bytes())["choice"]
    if selection.get("format") != "local-force-v1":
        raise ValueError("Use the local force adapter for a displacement")
    prediction = Designer.open(folder).predict(prompt, axes.ACTIONS, keep=6)
    probabilities = dict(zip(prediction["moves"], prediction["probabilities"], strict=True))
    return dict(
        source="model",
        policy=selection["recommended"],
        adapter_sha256=digest(manifest),
        legal_mass=prediction["legal_mass"],
        conditional={a: probabilities[a] for a in axes.ACTIONS},
    )


def run(args):
    if args.output.exists():
        raise FileExistsError("Use a fresh output folder")
    labels, xyz, local, prompt = describe(args.frame, args.center, args.method)
    sha = digest(args.frame)
    if args.recorded:
        info = recorded(args.recorded, sha, args.center, prompt, args.distance)
    elif args.adapter:
        info = model_reply(args.adapter, prompt)
    else:
        info = dict(source="manual")
    choice = args.choice or max(info["conditional"], key=info["conditional"].get)
    vector = local.moves[axes.ACTIONS.index(choice)] * args.distance
    moved = xyz.copy()
    moved[args.center] += vector
    radii = np.linalg.norm(moved - moved[args.center], axis=1)
    if np.min(np.delete(radii, args.center)) <= 0.35:
        raise ValueError("This step would overlap another site")
    result = dict(
        frame_sha256=sha,
        center=args.center,
        method=args.method,
        prompt=prompt,
        answer=choice,
        neighbors=local.order.tolist(),
        local_to_file=local.basis.T.tolist(),
        distance_angstrom=args.distance,
        displacement_angstrom=vector.tolist(),
        prediction=info,
    )
    if "gfn2_xtb_delta_ev" in info:
        result["measured_gfn2_xtb_delta_ev"] = info["gfn2_xtb_delta_ev"][choice]
    args.output.mkdir(parents=True)
    path = args.output / "moved.xyz"
    with path.open("x") as f:
        print(len(labels), file=f)
        print(
            f"One frozen-geometry step in angstroms | index {args.center} | local {choice}", file=f
        )
        for element, v in zip(labels, moved, strict=True):
            print(element, *[format(x, ".17g") for x in v], file=f)
    result["output_sha256"] = digest(path)
    atomic_json(args.output / "step.json", result)
    return result
