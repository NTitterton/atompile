"""Train a mounting policy and an opponent directly from the public simulation tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import export_testers as opponents
import fit_coordinates as base
import torch
from safetensors.torch import load

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import stress_policy as policy
from nanollm.gears import turn_models
from nanollm.posttrain import stress_play as game


def settings(variant, arm, horizon, warm):
    stress = opponents.fit.CONFIG
    spatial = base.export.fit.checks.CONFIG
    if digest(stress) != opponents.fit.PIN or digest(spatial) != base.CONFIG:
        raise ValueError("Different stress or placement protocol")
    cfg, arch = [json.loads(p.read_bytes()) for p in (stress, spatial)]
    if (
        cfg["seeds"] != arch["seeds"]
        or cfg["coordinate_protocol"] != base.CONFIG
        or arm not in cfg["opponents"]
        or variant not in cfg["designers"]
        or horizon not in cfg["stages"]
        or (warm and variant != "geometry")
    ):
        raise ValueError("Unknown study or unsupported starting policy")
    return cfg, arch


def restore(arch, horizon):
    """Read only the released geometry supervisor, never an already challenged designer."""
    name = f"{horizon}-sft"
    state = load(turn_models.load(name).serialize())
    if state.pop("layout").tolist() != [1, base.pick.MODES.index("geometry"), *arch["seeds"]]:
        raise ValueError("Wrong starting network")
    result = {}
    for i, seed in enumerate(arch["seeds"]):
        net = base.model.Network(arch, "geometry", seed)
        net.load_state_dict({key: w[i] for key, w in state.items()}, strict=True)
        result[seed] = net
    return result


def study(training, arch, cfg, variant, arm, horizon, warm):
    if warm:
        nets = restore(arch, horizon)
        history = {str(s): {} for s in nets}
    else:
        nets, history = base.play(arch, variant, training, {"train": "sft"})
    testers = {}
    x, outcomes = training["play"]
    for seed, net in nets.items():
        rival = game.Tester(cfg["tester"], arm, cfg["stages"][horizon], seed)
        epochs = list(game.train(net, x, outcomes, cfg, seed, rival))
        history[str(seed)]["play"] = epochs
        if rival.learned:
            testers[seed] = rival
        print(seed, arm, epochs[-1]["ordinary"], epochs[-1]["challenged"], flush=True)
    return nets, testers, history


def save(folder, archive, seen, nets, testers, history, measurements, variant, arm, horizon, warm):
    """Write both players, their checksums and designer choices on ungraded prompts."""
    mode = dict(physical=True, states=variant == "spatial")
    path = folder / "designer.safetensors"
    path.write_bytes(base.export.combine(variant, nets).serialize())
    actor = digest(path)
    designer = base.pick.CoordinatePicker.open(path, mode=variant, sha256=actor)
    decisions = base.freeze(archive, mode, seen, folder, designer, nets)
    tester = None
    if testers:
        path = folder / "tester.safetensors"
        n = policy.SIZES[horizon]
        path.write_bytes(opponents.combine(arm, n, testers).serialize())
        tester = digest(path)
        model = policy.StressPolicy.open(path, arm=arm, n=n, sha256=tester)
        for role in ("validation", "test"):
            rows, _ = base.read_prompts(archive, role)
            geom = base.model.Batch.read(rows, None, dict(physical=True, states=False))
            opponents.check(model, testers, geom)
    epochs = [e for h in history.values() for e in h["play"]]
    result = dict(
        dataset=archive.sha256,
        feedback=horizon,
        variant=variant,
        opponent=arm,
        initial=turn_models.POLICIES[f"{horizon}-sft"] if warm else None,
        protocol=opponents.fit.PIN,
        coordinate_protocol=base.CONFIG,
        measurements=measurements,
        designer=actor,
        tester=tester,
        decisions=decisions,
        code={
            Path(m).name: digest(Path(m))
            for m in (
                __file__,
                base.__file__,
                base.model.__file__,
                base.model.game.__file__,
                base.pick.__file__,
                base.machine_turns.__file__,
                base.features.__file__,
                base.ta.__file__,
                base.export.__file__,
                game.__file__,
                policy.__file__,
                opponents.__file__,
            )
        },
        torch=str(torch.__version__),
        seeds=history,
        supervised_updates=sum(e["updates"] for h in history.values() for e in h.get("train", [])),
        proposals=sum(e["proposals"] for e in epochs),
        designer_updates=sum(e["updates"] for e in epochs),
        tester_updates=sum(e["tester_updates"] for e in epochs),
    )
    atomic_json(folder / "training.json", result)
    return result


def fit(archive, out, variant, arm, horizon, *, warm=False):
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(archive.root):
        raise ValueError("Use a fresh output folder outside the dataset")
    cfg, arch = settings(variant, arm, horizon, warm)
    schedule = base.syllabus(archive, variant, "league", horizon)
    if warm:
        schedule.pop("train")
    seen = set()
    training, measurements = base.prepare(
        archive, arch["variants"][variant], schedule, horizon, seen
    )
    nets, testers, history = study(training, arch, cfg, variant, arm, horizon, warm)
    del training
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "trial"
        path.mkdir()
        result = save(
            path, archive, seen, nets, testers, history, measurements, variant, arm, horizon, warm
        )
        path.rename(out)
    print(
        result["proposals"],
        "proposals",
        result["designer_updates"],
        "designer updates",
        result["tester_updates"],
        "tester updates",
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--dataset", type=Path, default=base.V1)
    p.add_argument("--sha256", default=base.MACHINES)
    p.add_argument("--variant", choices=game.MODES, default="geometry")
    p.add_argument("--feedback", choices=policy.SIZES, default="short")
    p.add_argument("--opponent", choices=game.ARMS, default="conditional")
    p.add_argument(
        "--use-supervisor", action="store_true", help="Begin at the bundled geometry SFT weights"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit(
        Snapshot(a.dataset, sha256=a.sha256),
        a.out,
        a.variant,
        a.opponent,
        a.feedback,
        warm=a.use_supervisor,
    )
