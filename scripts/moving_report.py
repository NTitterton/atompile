"""Compare the quasistatic and moving screens on every matched signed load and mount."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import bank, kinetic, moving, parts
from nanollm.posttrain.arena import evaluate_mesh


def ratio(a, b):
    return a / b if b else None


def counts(pass_static, success, finished):
    tested = pass_static.size
    kept = int(pass_static.sum())
    ok = int(success.sum())
    both = int((pass_static & success).sum())
    return dict(
        cases=tested,
        pass_static=kept,
        pass_moving=ok,
        both=both,
        static_only=kept - both,
        moving_only=ok - both,
        neither=tested - kept - ok + both,
        completed_if_static=ratio(int((pass_static & finished).sum()), kept),
        pass_moving_if_static=ratio(both, kept),
        pass_static_if_moving=ratio(both, ok),
    )


def matched(mesh, table, root, support):
    loads = np.asarray(moving.LOADS)
    ids = [bank.SIGNED.index(f) for f in loads]
    static = bank.load_mesh(root, mesh)[:, :, :, ids, :]
    ratio_value = parts.Mesh.parse(mesh).ratio
    _, passed = evaluate_mesh(static, loads, ratio_value, "smooth", support)
    data = table.values
    _, valid, accurate = kinetic.assess(data, support, "delivery")
    done = data["state"] == 0
    force = static[..., bank.METRICS.index("max_reaction_nn")]
    if passed.shape != valid.shape[:-1] or (valid & ~accurate).any():
        raise ValueError("Noncorresponding cases")
    output = {}
    vectors = {}
    for i, period in enumerate(moving.SPEEDS):
        success = valid[..., i]
        finished = done[..., i]
        panel = counts(passed, success, finished)
        choose = passed & finished & (force > 1e-6)
        ratios = data["peak_reaction_nn"][..., i][choose] / force[choose]
        if not np.isfinite(ratios).all():
            raise ValueError("Nonfinite paired loads")
        panel["reaction_pairs"] = len(ratios)
        panel["reaction_ratio_quantiles"] = (
            np.quantile(ratios, [0.1, 0.5, 0.9, 0.99]).tolist() if len(ratios) else None
        )
        output[str(period)] = panel
        vectors[str(period)] = (passed, success, finished, ratios)
    return output, vectors


def main(root, briefs, support):
    combined = {str(t): [] for t in moving.SPEEDS}
    contributions = {}
    state = Counter()
    steps = valid = 0
    files = {}
    inputs = {}
    for role in ("train", "play", "validation", "test"):
        meta = json.loads((briefs / (role + ".json")).read_bytes())
        if (
            meta["sha256"] != digest(briefs / (role + ".parquet"))
            or meta["role"] != role
            or meta["split"] != ("train" if role == "play" else role)
        ):
            raise ValueError("Changed motion requests")
        for name, identity in meta["input_hashes"].items():
            if name in files and identity != files[name]:
                raise ValueError("Different training and play surfaces")
            files[name] = identity
        inputs[role] = {k: meta[k] for k in ("sha256", "count", "groups", "diagnostics")}
    for partition, pairs in bank.GEARS.items():
        for mesh in pairs:
            for clock in bank.CLOCKS:
                name = f"{mesh}-k{clock}.parquet"
                if digest(root / "moving" / partition / name) != files[name]:
                    raise ValueError("Motion input changed")
            table = kinetic.Motions.read(mesh, root / "moving")
            detail = kinetic.summarize(table)
            steps += detail["steps"]
            valid += detail["work_checks_passed"]
            state.update(detail["status"])
            data, arrays = matched(mesh, table, root, support)
            for key, collection in arrays.items():
                combined[key].append(collection)
            contributions[mesh] = dict(split=partition, moving=detail, matched=data)
    total = {}
    for period, rows in combined.items():
        static, success, done, r = [
            np.concatenate([np.ravel(a) for a in c]) for c in zip(*rows, strict=True)
        ]
        total[period] = dict(
            **counts(static, success, done),
            reaction_pairs=len(r),
            reaction_ratio_quantiles=np.quantile(r, [0.1, 0.5, 0.9, 0.99]).tolist()
            if len(r)
            else None,
        )
    if sum(state.values()) != sum(v["cases"] for v in total.values()):
        raise ValueError("Unmatched cases")
    return dict(
        total=dict(
            placements=sum(state.values()) // (len(moving.LOADS) * len(moving.SPEEDS)),
            runs=sum(state.values()),
            states=dict(state),
            steps=steps,
            work_checks_passed=valid,
        ),
        settings=dict(
            support_nn=support,
            loads_pn_nm=moving.LOADS,
            periods_ps=moving.SPEEDS,
            dt_ps=moving.DT,
            pitches=moving.PITCHES,
            reaction_quantiles=[0.1, 0.5, 0.9, 0.99],
        ),
        matched=total,
        meshes=contributions,
        requests=inputs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gears", type=Path, default=Path("artifacts/atompile/gears"))
    p.add_argument("--briefs", type=Path, default=Path(".local/trial/drive"))
    p.add_argument("--report", type=Path, default=Path("reports/moving.json"))
    p.add_argument("--support", type=float, default=8)
    a = p.parse_args()
    result = main(a.gears, a.briefs, a.support)
    atomic_json(a.report, result)
    print(result["total"], result["matched"])
