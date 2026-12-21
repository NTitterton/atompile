"""Audit every fast estimate for the five proposals in the earlier training games."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import fast_tables as tables
import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import cycle_game
from nanollm.gears import fast_estimates as fe
from nanollm.gears import turn_metrics as tm

TRAIN = "a92971f2337ad3523a2ff1ed1aac27149e7357c5080f05314baa2b49775baf48"


def errors(p, x, actual, y):
    """Preserve the direction of both classification errors and their contribution to work."""
    if any(v.shape != p.shape for v in (x, actual, y)) or not p.size:
        raise ValueError("Unequal measurements")
    for flags, values in [(p, x), (actual, y)]:
        if (
            flags.dtype != np.bool_
            or not np.isfinite(values).all()
            or values[~flags].any()
            or values.min() < 0
            or values.max() > 1.01000001
        ):
            raise ValueError("Expected bounded delivery and zero for failures")
    joint, extra, missed = p & actual, p & ~actual, ~p & actual
    delta = x - y
    bias = float(delta.mean())
    contributions = dict(
        joint=float(delta[joint].sum() / p.size),
        false_pass=float(x[extra].sum() / p.size),
        false_rejection=float(-y[missed].sum() / p.size),
    )
    if abs(bias - sum(contributions.values())) > 1e-12:
        raise ValueError("Inconsistent attribution")
    return dict(
        trials=p.size,
        estimated=int(p.sum()),
        direct=int(actual.sum()),
        both_passed=int(joint.sum()),
        both_failed=int((~(p | actual)).sum()),
        false_pass=int(extra.sum()),
        false_rejection=int(missed.sum()),
        estimated_delivery=tm.average(x),
        direct_delivery=tm.average(y),
        bias=bias,
        mae=float(np.abs(delta).mean()),
        contributions=contributions,
        on_common_passes=dict(
            estimated=tm.average(x[joint]),
            direct=tm.average(y[joint]),
            delta=tm.average(delta[joint]),
            mae=tm.average(np.abs(delta[joint])),
        ),
    )


def overview(mesh, p, x, actual, y):
    mesh = np.asarray(mesh)
    if p.ndim != 3 or len(mesh) != len(p) or p.shape[-1] != 4:
        raise ValueError("Expected a complete four-condition table")

    def group(take):
        block = [z[take] for z in (p, x, actual, y)]
        return dict(
            total=errors(*block),
            conditions={k: errors(*(z[..., i] for z in block)) for i, k in enumerate(fe.ta.CASES)},
        )

    return dict(
        all=group(slice(None)), meshes={str(k): group(mesh == k) for k in sorted(set(mesh))}
    )


def measure(source, grid):
    examples = []
    tokens = set()
    predicted = []
    true = []
    for b in source.batches("episodes", "train", batch_size=128):
        rows = b.to_pylist()
        menus = [cycle_game.ProposalSet.from_row(r) for r in rows]
        q = [fe.encoding.parse(m.prompt) for m in menus]
        take = np.array([[fe.ta.CODES.index(c) for c in m.codes] for m in menus])
        p, x = grid.predict(q)
        at = np.arange(len(rows))[:, None], take
        predicted.append((p[at], x[at]))
        yes = np.array(
            [[[t["admissible"] for t in opt["trials"]] for opt in r["proposals"]] for r in rows]
        )
        true.append((yes, np.array([cycle_game.delivery(r) for r in rows])))
        for item, row in zip(q, rows, strict=True):
            if (
                item.mesh != row["mesh"]
                or item.support != row["support_nn"]
                or item.mesh not in tables.source.bank.GEARS["train"]
            ):
                raise ValueError("Different request or role")
            examples.append(item.mesh)
            tokens.update(t["token"] for o in row["proposals"] for t in o["trials"])
    if len(tokens) != 27724 or len(examples) != 4800:
        raise ValueError("Expected the training edition of Cycle Play")
    p, x, a, y = [
        np.concatenate([r[i] for r in block]) for block in (predicted, true) for i in (0, 1)
    ]
    if p.shape != (4800, 5, 4):
        raise ValueError("Expected five proposals per game")
    result = overview(examples, p, x, a, y)
    result["settings"] = len(tokens)

    # This is an in-sample diagnostic. Ties follow the original five proposal ranks.
    def score(which):
        key = np.arange(len(p)), which
        return dict(
            estimates=float(x[key].mean()),
            delivery=float(y[key].mean()),
            actual=int(a[key].sum()),
            perfect=int(a[key].all(-1).sum()),
        )

    result["selection"] = dict(
        first=score(np.zeros(len(p), int)),
        estimated=score(x.mean(-1).round(10).argmax(-1)),
        oracle=score(y.mean(-1).argmax(-1)),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("artifacts/experiments/cycle-play"))
    parser.add_argument("--out", type=Path, default=Path("reports/fast-cycle-play.json"))
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if a.out.resolve().is_relative_to(a.snapshot.resolve()):
        parser.error("Write outside the source")
    result = dict(
        source=TRAIN,
        estimates=digest(tables.RECEIPT),
        script=digest(Path(__file__)),
        **measure(Snapshot(a.snapshot, sha256=TRAIN), tables.read()),
    )
    if not a.verify:
        if a.out.exists():
            raise FileExistsError("Use --verify or choose a different output")
        atomic_json(a.out, result)
    if result != json.loads(a.out.read_bytes()):
        raise ValueError("Different training diagnostic")
    print(result["all"]["total"])
    print(result["selection"])
