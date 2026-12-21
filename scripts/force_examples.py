"""Replay all native contact answers on exact exported frames with measured energies."""

import argparse
from pathlib import Path

import numpy as np

from atompile import contact, curriculum, steps
from atompile.fetch import atomic_json, digest
from atompile.tasks import fingerprint
from nanollm import contact_probe
from nanollm import local_axes as axes
from nanollm.directions import analysis, move
from nanollm.replay import fingerprint as checksum


def record(a):
    manifest = a.adapter / "designer.json"
    config = contact.load(manifest)
    test = contact.load(a.study / "test/result.json")
    if (
        config["choice"] != test["selection"]
        or test["adapter"] != config["files"]
        or config["choice"]["format"] != "local-force-v1"
        or any(digest(a.adapter / k) != value for k, value in config["files"].items())
    ):
        raise ValueError("Incompatible force model")
    policy = config["choice"]["recommended"]
    path = a.study / "test/contacts_local" / (policy + ".json")
    examples = list(curriculum.examples([a.diagnostic / "contacts_local.parquet"]))
    analysis.choices(path, test["results"]["contacts_local"][policy], examples)
    panel, _, _ = analysis.energy_inputs(a.electrons, a.diagnostic)
    menu = {
        (r["fragment"], r["center"], r["step_angstrom"], r["answer"]): r
        for r in panel
        if r["frame"] == "local"
    }
    responses = []
    for pred, example in zip(contact.load(path), examples, strict=True):
        center = example.source_rows[0]
        xyz = a.geometries / (example.source + ".xyz")
        _, _, axes_here, prompt = move.describe(xyz, center, contact_probe.METHOD)
        if fingerprint(prompt) != example.id:
            raise ValueError("Geometry does not reproduce the model's question")
        table = {}
        for distance in axes.STEPS:
            moves = [menu[example.source, center, distance, label] for label in axes.ACTIONS]
            if not np.allclose(
                axes_here.moves, [m["direction"] for m in moves], atol=1e-10, rtol=0
            ):
                raise ValueError("Mismatched direction vectors")
            table[str(distance)] = [m["change_ev"] for m in moves]
        responses.append(dict(**pred, frame=digest(xyz), center=center, energy_ev=table))
    data = dict(
        format="local-contact-v1",
        policy=policy,
        adapter_sha256=digest(manifest),
        revision=config["revision"],
        predictions=digest(path),
        inputs=steps.check_questions(a.diagnostic),
        responses=responses,
    )
    archive = dict(data=data, sha256=checksum(data))
    if a.output.exists() and contact.load(a.output) != archive:
        raise FileExistsError("Existing recordings differ")
    atomic_json(a.output, archive)
    for example in examples:
        sha = digest(a.geometries / (example.source + ".xyz"))
        for distance in axes.STEPS:
            move.recorded(a.output, sha, example.source_rows[0], example.prompt, distance)
    print(policy, len(responses), "contact replies checked at both step sizes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("runs/direction"))
    p.add_argument("--diagnostic", type=Path, default=Path("runs/steps"))
    p.add_argument("--electrons", type=Path, default=Path("runs/electrons"))
    p.add_argument("--geometries", type=Path, default=Path("examples/contacts"))
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm-force"))
    p.add_argument("--output", type=Path, default=Path("examples/contacts/moves.json"))
    record(p.parse_args())
