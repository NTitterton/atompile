"""Trained geometry policies and stress testers, independent of a language model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

from atompile.fetch import atomic_json, digest
from atompile.integrity import RIVAL_POLICIES
from nanollm.gears.tournament import fingerprint

from . import features, game, league, policy, program

FORMAT = RIVAL_POLICIES
WEIGHTS = "policies.safetensors"
INDEX = "architecture.json"


def template(seed, arm):
    actor, opponent = policy.initialize(seed)
    if arm == "supervised":
        return dict(actor=actor, tester=opponent)
    if arm not in ("league", "direct", "frozen"):
        raise ValueError("Unknown trained policy")
    return dict(actor=actor, tester=opponent if arm == "league" else None)


def bundles():
    for seed in game.settings()["training"]["seeds"]:
        for arm in ("supervised", "frozen", "direct", "league"):
            yield seed, arm


def position(root, seed, arm):
    if (seed, arm) not in bundles():
        raise ValueError("Unknown checkpoint")
    return root / str(seed) / arm / ("start.npz" if arm == "supervised" else "final.npz")


def export(folder, training):
    values = {}
    identities = {}
    for seed, arm in bundles():
        src = position(training, seed, arm)
        players = template(seed, arm)
        league.load_checkpoint(src, players)
        arrays = league.weights(players)
        prefix = f"{seed}.{arm}"
        identities[prefix] = dict(sha256=digest(src), order=list(arrays))
        values.update({prefix + "." + k: v for k, v in arrays.items()})
    path = folder / WEIGHTS
    if path.exists() or (folder / INDEX).exists():
        raise FileExistsError("Already exported")
    folder.mkdir(parents=True, exist_ok=True)
    save_file(values, path)
    meta = dict(
        format=FORMAT,
        game=game.PIN,
        weights=digest(path),
        identities=identities,
        tags=list(program.FIELDS),
        digits=[list(v) for v in program.domains()],
        sizes=dict(
            actor=sum(p.numel() for p in policy.Actor().parameters()),
            tester=sum(p.numel() for p in policy.Tester().parameters()),
        ),
        input_shape=dict(design=[42], motions=[4, 22], installation=[7]),
        descriptors=fingerprint([np.round(features.geometry(i), 10).tolist() for i in (0, 1)]),
    )
    atomic_json(folder / INDEX, meta)
    return meta


def read(folder):
    path = folder / WEIGHTS
    spec = json.loads((folder / INDEX).read_bytes())
    if (
        spec["format"] != FORMAT
        or spec["game"] != game.PIN
        or spec["weights"] != digest(path)
        or spec["digits"] != [list(v) for v in program.domains()]
        or spec["tags"] != list(program.FIELDS)
        or spec["descriptors"]
        != fingerprint([np.round(features.geometry(i), 10).tolist() for i in (0, 1)])
    ):
        raise ValueError("Unexpected model or atomic features")
    packed = load_file(path)
    allowed = {f"{s}.{k}" for s, k in bundles()}
    if set(spec["identities"]) != allowed:
        raise ValueError("Unexpected list of fits")
    models = {}
    for seed, arm in bundles():
        label = f"{seed}.{arm}"
        current = template(seed, arm)
        meta = spec["identities"][label]
        if meta["order"] != list(league.weights(current)):
            raise ValueError("Different parameter layout")
        for role, model in current.items():
            if model is None:
                continue
            state = {}
            for key, reference in model.state_dict().items():
                array = packed.pop(f"{label}.{role}.{key}", None)
                if (
                    array is None
                    or array.shape != tuple(reference.shape)
                    or array.dtype != np.float64
                    or not np.isfinite(array).all()
                ):
                    raise ValueError("Missing or malformed parameter")
                state[key] = torch.from_numpy(array.copy())
            if sum(p.numel() for p in model.parameters()) != spec["sizes"][role]:
                raise ValueError("Different parameter count")
            model.load_state_dict(state, strict=True)
            model.requires_grad_(False).eval()
        models[seed, arm] = current
    if packed:
        raise ValueError("Unexpected tensor names")
    return spec, models


def recover(folder, dest):
    """Recreate the exact original numerical checkpoints for offline training replay."""
    spec, players = read(folder)
    for (seed, arm), models in players.items():
        expected = spec["identities"][f"{seed}.{arm}"]["sha256"]
        path = position(dest, seed, arm)
        if league.save_checkpoint(path, models, verify=False) != expected:
            raise ValueError("Could not reproduce the pinned NumPy checkpoint")
    return spec


@dataclass(frozen=True)
class Players:
    actor: policy.Actor | None
    tester: policy.Tester | None

    @classmethod
    def open(cls, folder, *, sha256, seed, arm="league"):
        from atompile import integrity

        if integrity.verify(Path(folder), sha256=sha256).get("experiment") != FORMAT:
            raise ValueError("Different trained policies")
        _, models = read(Path(folder))
        if arm == "local":
            return cls(None, None)
        if (seed, arm) not in models:
            raise ValueError("Unknown trained policy")
        z = models[seed, arm]
        return cls(z["actor"], z["tester"] if arm == "league" else None)

    @torch.no_grad()
    def offers(self, parent, options):
        return policy.advice(self.tester, [parent], [options])[0].tolist()

    @torch.no_grad()
    def probabilities(self, parent, stress, launches, *, mode=None):
        """Return probabilities over each legal edit axis, including local exploration."""
        game.check(parent, stress, game.settings()["training"] if mode is None else mode, launches)
        features = policy.observe([parent], [stress], [launches])
        return [t[0].tolist() for t in policy.distribution(self.actor, *features)]

    def pick(self, parent, stress, launches, *, mode=None):
        tables = self.probabilities(parent, stress, launches, mode=mode)
        action = [int(np.argmax(v)) for v in tables]
        return program.Edit.from_tokens(program.diagnosis(launches), action)
