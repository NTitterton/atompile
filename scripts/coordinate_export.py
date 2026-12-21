"""Pack the three seeds of each placement policy and check every frozen decision."""

from __future__ import annotations

import argparse
import copy
import hashlib
from pathlib import Path

import coordinate_choices as choices
import coordinate_fit as fit
import cycle_trials as tables
import numpy as np
import torch
import turn_learn as training

from atompile.fetch import digest
from nanollm.gears import coordinate_inputs as coords
from nanollm.gears import coordinate_picker as pick
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

panel = fit.panel
ROLES = ("validation", "test")
TOLERANCE = 2e-5


def combine(mode, nets):
    if tuple(nets) != pick.SEEDS or len({id(n) for n in nets.values()}) != len(nets):
        raise ValueError("Expected three distinct networks in registered seed order")
    weights = [m.state_dict() for m in nets.values()]
    keys = pick.shapes(mode)
    if any(w.keys() != keys.keys() for w in weights):
        raise ValueError("Inconsistent network inputs")
    return pick.CoordinatePicker(mode, {k: np.stack([w[k].numpy() for w in weights]) for k in keys})


def inputs(a):
    """Load prompts, GPT-OSS states and moves only. Never open the test outcome table."""
    a.dest = a.reports
    meta = panel.read(choices.report(a))
    if (
        meta["protocol"] != digest(fit.checks.CONFIG)
        or meta["script"] != digest(Path(choices.__file__))
        or meta["stage"] != a.stage
        or meta["training"] != digest(fit.receipt(a))
    ):
        raise ValueError("Changed settings or training record")
    recorded = list(tables.rows(tables.read(choices.table(a), meta["choices"])))
    states = training.receipts(a, a.stage)["states"]
    roles = {}
    for role in ROLES:
        ref = states[role]
        rows = fit.store.load(a.cache, role, "prompts", ref["prompts"]).to_pylist()
        ids = [r["id"] for r in rows]
        saved = [r for r in recorded if r["role"] == role]
        if (
            len(set(ids)) != ta.SIZES[role]
            or fingerprint(ids) != meta["roles"][role]["order"]
            or [r["id"] for r in saved] != ids
        ):
            raise ValueError("Changed request order")
        t = fit.store.load(a.cache, role, "states", ref["states"])
        hidden = fit.game.Inputs.read(t, ids).hidden
        roles[role] = (rows, saved, hidden)
    if len(recorded) != sum(ta.SIZES[k] for k in ROLES):
        raise ValueError("Unexpected evaluation records")
    return roles


def restore_forecast(player, nets, batch):
    """Restore each native network from the three-seed file, including fitted buffers."""
    values = []
    for i, seed in enumerate(pick.SEEDS):
        restored = copy.deepcopy(nets[seed])
        weights = {k: torch.from_numpy(v[i]) for k, v in player._weights.items()}
        restored.load_state_dict(weights, strict=True)
        if any(not torch.equal(v, weights[k]) for k, v in nets[seed].state_dict().items()):
            raise ValueError("Changed exported network weights")
        values.append(restored.forecast(batch).exp().numpy().astype(np.float64))
    return np.mean(values, axis=0)


def compare(loaded, key, nets, rows, saved, hidden, batch):
    ref = np.mean(
        [m.forecast(batch).exp().numpy().astype(np.float64) for m in nets.values()], axis=0
    )
    actual = loaded.predict([r["prompt"] for r in rows], hidden=hidden)
    expected = [r[key] for r in saved]
    delta = float(np.max(np.abs(actual - ref)))
    moves = [ta.CODES[i] for i in fit.game.preferred(actual)]
    native = [ta.CODES[i] for i in fit.game.preferred(ref)]
    if not np.isfinite(delta) or delta > TOLERANCE:
        raise ValueError("Different conditional probabilities")
    recovered = restore_forecast(loaded, nets, batch)
    if native != expected or not np.array_equal(ref, recovered):
        raise ValueError(f"Changed {key} choices or native predictions after export")
    # The geometry-only players ship without Torch. Require the portable calculation to
    # agree on every move there. For controls that need GPT-OSS states, keep the exact
    # Torch answer above and report any near tie that changes under the NumPy kernels.
    different = []
    for i, (x, y) in enumerate(zip(native, moves, strict=True)):
        if x == y:
            continue
        j, k = ta.CODES.index(x), ta.CODES.index(y)
        gap = float(ref[i, j] - ref[i, k])
        if (
            hidden is None
            or loaded.mode == "geometry"
            or max(abs(gap), abs(actual[i, k] - actual[i, j])) > 1e-6
        ):
            raise ValueError(f"Changed {key} choice outside a hidden-state near tie")
        print(key, rows[i]["id"], "original", x, "NumPy", y, "native gap", gap, flush=True)
        different.append(dict(id=rows[i]["id"], native=x, numpy=y, max_gap=1e-6))
    return dict(
        requests=len(rows),
        probabilities=int(actual.size),
        selections=fingerprint({r["id"]: m for r, m in zip(rows, native, strict=True)}),
        **(dict(numpy_changes=different) if different else {}),
    ), delta


def run(a):
    cfg = fit.checks.settings()
    if tuple(cfg["seeds"]) != pick.SEEDS or set(cfg["variants"]) != set(pick.MODES):
        raise ValueError("Changed architecture or seeds")
    trained = fit.verify(a)
    roles = inputs(a)
    receipt = a.reports / f"coordinates-{a.stage}-export.json"
    summary = dict(
        stage=a.stage,
        seeds=list(pick.SEEDS),
        training=digest(fit.receipt(a)),
        predictions=digest(choices.report(a)),
        encoder=digest(Path(coords.__file__)),
        reader=digest(Path(pick.__file__)),
        script=digest(Path(__file__)),
        tolerance=TOLERANCE,
        policies={},
    )
    if not a.verify:
        a.weights.mkdir(parents=True, exist_ok=True)
    for mode, spec in cfg["variants"].items():
        batches = {
            role: fit.model.Batch.read(rows, h if spec["states"] else None, spec)
            for role, (rows, _, h) in roles.items()
        }
        for step in cfg["steps"]:
            key = f"{mode}.{step}"
            nets = {seed: fit.restored(a.out, trained[f"{key}.{seed}"], cfg) for seed in pick.SEEDS}
            raw = combine(mode, nets).serialize()
            sha = hashlib.sha256(raw).hexdigest()
            path = a.weights / f"turn-{a.stage}-{mode}-{step}.safetensors"
            if not a.verify and not path.exists():
                with path.open("xb") as stream:
                    stream.write(raw)
            loaded = pick.CoordinatePicker.open(path, mode=mode, sha256=sha)
            checks = {}
            errors = []
            for role, (rows, saved, h) in roles.items():
                checks[role], delta = compare(
                    loaded,
                    key,
                    nets,
                    rows,
                    saved,
                    h.numpy() if spec["states"] else None,
                    batches[role],
                )
                errors.append(delta)
            print(key, len(raw), max(errors), sha, flush=True)
            summary["policies"][key] = dict(
                sha256=sha, bytes=len(raw), file=path.name, checks=checks
            )
    if a.verify:
        if panel.read(receipt) != summary:
            raise ValueError("Different exported policies")
    else:
        panel.source.write_once(receipt, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    fit.options(parser)
    parser.add_argument("--weights", type=Path, default=Path("artifacts/coordinate-policies"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if any(
        args.weights.resolve().is_relative_to(p.resolve())
        for p in (args.reports, args.cache, args.out)
    ):
        parser.error("Use a separate output directory for exported policies")
    training.prepare()
    run(args)
