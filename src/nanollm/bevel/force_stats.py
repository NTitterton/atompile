"""Paired assembly-level force contrasts, plus free-atom error diagnostics."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np

from . import elastic, geometry
from . import forcecheck as fc

MODELS = ("airebo", "ensemble", "member_0", "member_1", "member_2", "member_3")
DELETIONS = tuple(f"without_{i}" for i in range(4))


def vectors(force, reference):
    """Equal member weights are applied to forces, before measuring lengths."""
    v = fc.resultant(force)
    prior = fc.resultant(reference)
    return np.stack((prior, v.mean(0), *v, *((v.sum(0) - row) / 3 for row in v)))


def cosine(v, w):
    d = float(np.linalg.norm(v) * np.linalg.norm(w))
    if d == 0:
        return None
    return float(np.clip((v @ w) / d, -1.0, 1.0))


def magnitudes(v):
    return np.linalg.norm(v, axis=-1)


def state(frame, energy, force, charge):
    fc.validate(energy, force, charge)
    info = frame.info
    ids = np.flatnonzero(~elastic.restraints("anchors"))
    if len(ids) != 9110 or frame.forces is None:
        raise ValueError("Changed restraints or missing force field")
    output = vectors(force, frame.forces)
    prior, mean = output[:2]
    members = output[2:6]
    free = force[:, ids].astype(np.float64)
    field = np.concatenate([frame.forces[None, ids], free.mean(0, keepdims=True), free])
    norms = magnitudes(field)
    max_id = ids[np.argmax(norms, axis=1)]
    body = geometry.assembly()
    max_q = np.abs(charge).argmax(axis=-1)
    spread = magnitudes(members - mean)
    angles = [cosine(v, w) for v, w in combinations(members, 2)]
    stats = dict(
        output_nn=output.tolist(),
        norm_nn=magnitudes(output).tolist(),
        versus_airebo_nn=magnitudes(output - prior).tolist(),
        cosine_to_airebo=[cosine(v, prior) for v in output],
        member_cosine=angles,
        member_rms_spread_nn=float(np.sqrt(np.mean(spread**2))),
        average_of_lengths_nn=float(magnitudes(members).mean()),
        free_rms_ev_a=np.sqrt(np.mean(norms**2, axis=1)).tolist(),
        free_rms_difference_ev_a=np.sqrt(
            np.mean(magnitudes(field - field[0]) ** 2, axis=1)
        ).tolist(),
        peak_free_ev_a=norms.max(axis=1).tolist(),
        peak_free_id=max_id.tolist(),
        peak_free_piece=body.chunks[max_id].tolist(),
        peak_free_atomic_number=body.numbers[max_id].tolist(),
        net_charge_e=charge.sum(1, dtype=np.float64).tolist(),
        peak_abs_charge_e=np.abs(charge).max(axis=-1).tolist(),
        peak_charge_id=max_q.tolist(),
        charge_over_one_e=(np.abs(charge) > 1).sum(axis=-1).tolist(),
        imbalance_nn=magnitudes(force.sum(1, dtype=np.float64) * fc.NN).tolist(),
    )
    return dict(
        state={
            k: info[k]
            for k in ("state_id", "case", "direction", "source_design", "design", "support", "peak")
        },
        source=info["array_sha256"],
        prediction=fc.array_hash(energy, force, charge),
        **stats,
    )


def index(rows, source):
    table = {}
    for row in rows:
        s = row["state"]
        k = tuple(s[name] for name in ("support", "case", "direction", "source_design", "design"))
        if k in table:
            raise ValueError("Duplicate measurement cell")
        table[k] = row
    # Two selected cross-placements lacked a valid AIREBO endpoint. These
    # omissions are fixed by the published parent, before neural predictions.
    expected = {
        (mode, case, sign, origin, build)
        for mode in source["states"]
        for case in range(source["placements"])
        for sign in source["directions"]
        for origin in source["sources"]
        for build in (source["reference"], source["selected"])
    }
    omitted = {
        (mode, case, 1, source["reference"], source["selected"])
        for mode in source["states"]
        for case in (9, 20)
    }
    if set(table) != expected - omitted:
        raise ValueError("Changed comparison set")
    return table, sorted(omitted)


def panels(table, mode, which, source, member):
    """Return independent sampling units, then the pose pairs within each unit."""
    ref = source["reference"]
    chosen = source["selected"]
    if which == "matched":
        combinations = [(v, v) for v in source["sources"]]
    elif which == "own":
        combinations = [(chosen, ref)]
    else:
        raise ValueError("Unsupported comparison")
    blocks = {}
    for case in range(source["placements"]):
        pairs = []
        for sign in source["directions"]:
            for sa, sb in combinations:
                a = table.get((mode, case, sign, sa, chosen))
                b = table.get((mode, case, sign, sb, ref))
                if a is None or b is None:
                    continue
                if which == "matched" and a["state"]["peak"] != b["state"]["peak"]:
                    raise ValueError("Designs were measured at different angles")
                pairs.append([a["norm_nn"][member], b["norm_nn"][member]])
        if len(pairs) == len(combinations) * len(source["directions"]):
            blocks[case] = pairs
    return blocks


def paired(groups, plan):
    keys = sorted(groups)
    data = np.asarray([groups[k] for k in keys])
    if data.ndim != 3 or data.shape[2] != 2 or not np.isfinite(data).all() or data.min() < 0:
        raise ValueError("Invalid or empty force panel")
    selected, reference = data.mean(1).T
    delta = selected - reference
    take = np.random.default_rng(plan["seed"]).integers(
        len(keys), size=(plan["resamples"], len(keys))
    )
    q = np.percentile(delta[take].mean(1), plan["percentiles"])
    return dict(
        installations=len(keys),
        pose_pairs=data.shape[1],
        cases=keys,
        selected=float(selected.mean()),
        reference=float(reference.mean()),
        delta=float(delta.mean()),
        lower=int((delta < 0).sum()),
        higher=int((delta > 0).sum()),
        interval=q.tolist(),
        per_installation=delta.tolist(),
    )


def summary(values):
    valid = np.array([v for v in values if v is not None], float)
    if not np.isfinite(valid).all():
        raise ValueError("Invalid statistic")
    if not valid.size:
        return dict(n=0)
    return dict(
        n=len(valid),
        mean=float(valid.mean()),
        minimum=float(valid.min()),
        median=float(np.median(valid)),
        q95=float(np.quantile(valid, 0.95)),
        maximum=float(valid.max()),
    )


def diagnostics(rows):
    def group(k, labels):
        return {name: summary(r[k][i] for r in rows) for i, name in enumerate(labels)}

    def opposite(a):
        return sum(v is not None and v < 0 for v in a)

    models = MODELS[2:]
    return dict(
        states=len(rows),
        output_nn=group("norm_nn", MODELS),
        rms_force_ev_a=group("free_rms_ev_a", MODELS),
        peak_free_ev_a=group("peak_free_ev_a", MODELS),
        rms_difference_ev_a=group("free_rms_difference_ev_a", MODELS),
        vector_difference_nn=group("versus_airebo_nn", MODELS),
        cosine=group("cosine_to_airebo", MODELS),
        opposing_airebo={
            k: opposite(r["cosine_to_airebo"][i] for r in rows) for i, k in enumerate(MODELS)
        },
        any_members_opposing=sum(opposite(r["member_cosine"]) > 0 for r in rows),
        spread_nn=summary(r["member_rms_spread_nn"] for r in rows),
        mean_of_lengths_nn=summary(r["average_of_lengths_nn"] for r in rows),
        peak_abs_charge_e=group("peak_abs_charge_e", models),
        net_charge_e=group("net_charge_e", models),
        imbalance_nn=group("imbalance_nn", models),
        atoms_over_one_e=group("charge_over_one_e", models),
        most_common_max_force_site={
            k: dict(Counter(str(r["peak_free_id"][i]) for r in rows).most_common(4))
            for i, k in enumerate(MODELS)
        },
        most_common_max_charge_site={
            k: dict(Counter(str(r["peak_charge_id"][i]) for r in rows).most_common(4))
            for i, k in enumerate(models)
        },
        max_force_state={
            k: max(rows, key=lambda r: r["peak_free_ev_a"][i])["state"]["state_id"]
            for i, k in enumerate(MODELS)
        },
    )


def analyze(rows):
    cfg = fc.settings()
    source = cfg["source"]
    table, excluded = index(rows, source)
    output = {}
    for mode in source["states"]:
        results = {
            choice: {
                name: paired(panels(table, mode, choice, source, i), cfg["analysis"])
                for i, name in enumerate(MODELS + DELETIONS)
            }
            for choice in ("matched", "own")
        }
        results["detail"] = diagnostics([r for r in rows if r["state"]["support"] == mode])
        output[mode] = results
    return dict(
        contrasts_nn=output,
        omissions=[list(k) for k in excluded],
        order=list(MODELS),
        sensitivity=list(DELETIONS),
        cosine_pairs=[list(x) for x in combinations(range(4), 2)],
        vectors=len(rows) * 4 * 10092,
        states=len(rows),
    )
