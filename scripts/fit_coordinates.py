"""Train and play a three-seed placement policy from Machines v1 or Full Turns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import coordinate_export as export
import fit_turns
import numpy as np
import pyarrow.parquet as pq
import torch

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import coordinate_inputs as features
from nanollm.gears import coordinate_picker as pick
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import coordinate_policy as model

MACHINES = "d830a58c9809a4da57c4e49cc23cf3e899a9e8b57647a546e5fb2f0b96b5d737"
CONFIG = "042684cabe170489fd41d07abe2471dcd7f039519aa5db9d3e6c119ed73b23c1"
V1 = Path("artifacts/snapshots/v1/machines")


def read_prompts(archive, role):
    if role not in ta.ROLES:
        raise ValueError("Unknown data partition")
    if archive.sha256 == MACHINES:
        key = f"data/design/{role}/drive.parquet"
        columns = ["id", "prompt"]
        if role in ("train", "play"):
            columns.append("details")
        with pq.ParquetFile(referenced(archive.root, archive.files, key)) as table:
            rows = table.read(columns=columns, use_threads=False).to_pylist()
    else:
        rows = ta.read(archive, role, "prompts").to_pylist()
    ids = [r["id"] for r in rows]
    if (
        any(r["id"] != ta.fingerprint(r["prompt"]) for r in rows)
        or len(rows) != ta.SIZES[role]
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Wrong number, repeated or modified requests")
    return rows, ids


def machines_feedback(archive, role, rows):
    """Regenerate just the training delivery tensors from the short v1 motion tables."""
    import portfolio

    from nanollm.gears.kinetic import assess
    from nanollm.posttrain.moving_arena import MovingBrief

    if archive.sha256 != MACHINES or role not in ("train", "play"):
        raise ValueError("Select a Machines fitting partition")
    briefs = [MovingBrief(**json.loads(r["details"])) for r in rows]
    meshes = sorted({b.mesh for b in briefs})
    obs = portfolio.observations(SimpleNamespace(machines=archive.root), meshes)
    deliveries = np.empty((len(rows), ta.N, 36), dtype=np.float64)
    for i, b in enumerate(briefs):
        v = b.outcomes(obs[b.mesh])
        _, ok, _ = assess(v, b.support, b.goal)
        deliveries[i] = np.where(ok, v["delivery_fraction"], 0)
    return deliveries


def inputs(archive, role, mode, seen):
    if archive.sha256 == MACHINES and mode["states"]:
        raise ValueError("GPT-OSS states require Full Turns")
    rows, ids = read_prompts(archive, role)
    if seen.intersection(ids):
        raise ValueError("Overlap between data partitions")
    seen.update(ids)
    hidden = None
    if mode["states"]:
        hidden = model.game.Inputs.read(ta.read(archive, role, "states"), ids).hidden
    return rows, ids, model.Batch.read(rows, hidden, mode)


def syllabus(archive, variant, step, horizon):
    if archive.sha256 == MACHINES:
        if variant != "geometry" or horizon != "short":
            raise ValueError("Machines contains short tests and printed briefs only")
    else:
        fit_turns.protocol(archive)
    if (
        variant not in pick.MODES
        or step not in ("sft", "direct", "league")
        or horizon not in ("short", "full")
    ):
        raise ValueError("Unknown fit")
    return {"train": "sft"} if step == "sft" else {"train": "sft", "play": step}


def prepare(archive, mode, schedule, horizon, seen):
    training, sources = {}, {}
    kind = "short" if horizon == "short" else "cycles"
    for role in schedule:
        if role not in ("train", "play"):
            raise ValueError("Only train and play supply feedback")
        rows, ids, x = inputs(archive, role, mode, seen)
        if archive.sha256 == MACHINES:
            d = machines_feedback(archive, role, rows)
        else:
            d = ta.unpack(kind, ta.read(archive, role, kind), ids)["delivery"]
        if d.shape != (len(rows), ta.N, 36 if horizon == "short" else 4):
            raise ValueError("Wrong feedback horizon")
        sources[role] = dict(order=fingerprint(ids), delivery=ta.array_key(d))
        training[role] = x, model.game.Outcomes(d)
        print(role, "checked", len(rows), "requests", d.size, "grades", flush=True)
    return training, sources


def play(cfg, variant, training, schedule):
    nets, history = {}, {}
    for seed in cfg["seeds"]:
        net = model.Network(cfg, variant, seed)
        log = {}
        for role, stage in schedule.items():
            x, feedback = training[role]
            log[role] = list(model.train(net, x, feedback, cfg, seed, stage))
            print(seed, stage, log[role][-1]["train_delivery"], flush=True)
        nets[seed] = net
        history[str(seed)] = log
    return nets, history


def freeze(archive, mode, seen, path, player, nets):
    choices = {}
    for role in ("validation", "test"):
        rows, ids, x = inputs(archive, role, mode, seen)
        prompts = [r["prompt"] for r in rows]
        p = player.predict(prompts, hidden=None if x.hidden is None else x.hidden.numpy())
        expected = np.mean(
            [m.forecast(x).exp().numpy().astype(np.float64) for m in nets.values()], axis=0
        )
        codes = model.game.preferred(p)
        if not np.allclose(p, expected, rtol=0, atol=export.TOLERANCE) or not np.array_equal(
            codes, model.game.preferred(expected)
        ):
            raise ValueError("Exported policy changed a prediction")
        answers = {k: ta.CODES[c] for k, c in zip(ids, codes, strict=True)}
        dest = path / (role + ".json")
        atomic_json(dest, answers)
        choices[role] = dict(
            questions=len(ids), distinct=len(set(answers.values())), sha256=digest(dest)
        )
    return choices


def fit(archive, out, variant, step, horizon):
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(archive.root):
        raise ValueError("Choose a fresh directory outside the dataset")
    config = export.fit.checks.CONFIG
    if digest(config) != CONFIG:
        raise ValueError("Changed coordinate protocol")
    cfg = json.loads(config.read_bytes())
    schedule = syllabus(archive, variant, step, horizon)
    mode = cfg["variants"][variant]
    seen = set()
    training, sources = prepare(archive, mode, schedule, horizon, seen)
    nets, history = play(cfg, variant, training, schedule)
    del training
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "trial"
        path.mkdir()
        weights = path / "policy.safetensors"
        weights.write_bytes(export.combine(variant, nets).serialize())
        sha = digest(weights)
        player = pick.CoordinatePicker.open(weights, mode=variant, sha256=sha)
        decisions = freeze(archive, mode, seen, path, player, nets)
        epochs = [e for stages in history.values() for seq in stages.values() for e in seq]
        log = dict(
            dataset=archive.sha256,
            protocol=CONFIG,
            feedback=horizon,
            variant=variant,
            objective=step,
            sha256=sha,
            schedule=schedule,
            measurements=sources,
            code={
                Path(f).name: digest(Path(f))
                for f in (
                    __file__,
                    model.__file__,
                    model.game.__file__,
                    features.__file__,
                    ta.__file__,
                    pick.__file__,
                    export.__file__,
                )
            },
            torch=str(torch.__version__),
            seeds=history,
            updates=sum(e["updates"] for e in epochs),
            duels=sum(e["duels"] for e in epochs),
            decisions=decisions,
        )
        atomic_json(path / "training.json", log)
        path.rename(out)
    print(sha, log["updates"], "updates", log["duels"], "duels", flush=True)
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dataset", type=Path, default=V1)
    parser.add_argument(
        "--sha256", default=MACHINES, help="Trusted manifest digest, defaults to Machines v1"
    )
    parser.add_argument("--feedback", choices=("short", "full"), default="short")
    parser.add_argument("--variant", choices=pick.MODES, default="geometry")
    parser.add_argument("--objective", choices=("sft", "league", "direct"), default="league")
    opt = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit(Snapshot(opt.dataset, sha256=opt.sha256), opt.out, opt.variant, opt.objective, opt.feedback)
