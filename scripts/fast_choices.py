"""Freeze all fast policy decisions before scoring, including the analytical control."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import coordinate_choices as compare
import cycle_trials as records
import fast_fit as fit
import field_export as original
import field_records as controls
import numpy as np

from atompile.fetch import digest
from nanollm.gears import fast_picker as pick
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

panel = fit.panel
OUTPUT = "fast-choices.json"
CHOICES = "fast-choices.csv.gz"
REFERENCE = "interpolated"
WEIGHTS = Path("runs/fast-export")


def combine(arm, nets, table):
    if tuple(nets) != pick.SEEDS or len(set(map(id, nets.values()))) != len(pick.SEEDS):
        raise ValueError("Expected three distinct networks in registered order")
    members = [v.state_dict() for v in nets.values()]
    dims = pick.shapes(arm)
    if any(v.keys() != dims.keys() for v in members):
        raise ValueError("Different fast network architecture")
    return pick.FastPicker(arm, {k: np.stack([v[k].numpy() for v in members]) for k in dims}, table)


def export(folder, arm, step, nets, table):
    raw = combine(arm, nets, table).serialize()
    folder.mkdir(parents=True, exist_ok=True)
    name = f"turn-full-{arm}-{step}.safetensors"
    target = folder / name
    if not target.exists():
        with target.open("xb") as out:
            out.write(raw)
    sha = hashlib.sha256(raw).hexdigest()
    loaded = pick.FastPicker.open(target, variant=arm, sha256=sha, estimates=table)
    return loaded, dict(file=name, sha256=sha, bytes=len(raw))


def choose(member, networks, rows, batch):
    scores = {k: m.forecast(batch).exp().numpy().astype(np.float64) for k, m in networks.items()}
    p = np.mean(list(scores.values()), axis=0)
    choose = fit.base.game.preferred
    native = choose(p)
    y = member.predict(
        [r["prompt"] for r in rows],
        hidden=batch.hidden.numpy() if batch.hidden is not None else None,
    )
    if not np.allclose(p, y, atol=original.TOLERANCE, rtol=0) or not np.array_equal(
        native, choose(y)
    ):
        raise ValueError("Different portable policy decision")
    return (
        {seed: choose(values) for seed, values in scores.items()},
        native,
        float(np.abs(p - y).max()),
    )


def run(a):
    cfg = fit.settings()
    menu = fit.check_menu(a.reports)["interpolated"]
    trained = fit.verify(a)
    old = controls.read(a.reports, "full")
    table = fit.tables.read()
    results = {}
    selected = {}
    exports = {}
    for arm, spec in cfg["variants"].items():
        for role in ("validation", "test"):
            rows, batch = fit.field.inputs(a, role, pick.VARIANTS[arm], table)
            ids = [q["id"] for q in rows]
            if role not in results:
                results[role] = rows
                selected[role] = {REFERENCE: np.array([ta.CODES.index(menu[role][i]) for i in ids])}
                direct = table.choose([fit.tables.fe.encoding.parse(t["prompt"]) for t in rows])
                if not np.array_equal(direct, selected[role][REFERENCE]):
                    raise ValueError("Changed analytical baseline")
            if (
                rows != results[role]
                or ids != list(menu[role])
                or ids != [r["id"] for r in old[role]]
                or (batch.hidden is not None) != spec["states"]
            ):
                raise ValueError("Order or prompt treatment changed")
            for step in cfg["steps"]:
                key = f"{arm}.{step}"
                nets = {s: fit.field.restore(a, trained[f"{key}.{s}"], cfg) for s in pick.SEEDS}
                policy, info = export(a.weights, arm, step, nets, table)
                if exports.setdefault(key, info) != info:
                    raise ValueError("Wrong portable weights")
                members, combined, delta = choose(policy, nets, rows, batch)
                print(role, key, delta, flush=True)
                for s, v in members.items():
                    selected[role][f"{key}.{s}"] = v
                selected[role][key] = combined
    if list(selected["validation"]) != list(selected["test"]):
        raise ValueError("Different policy roster")
    records_out = []
    for role, rows in results.items():
        records_out.extend(
            dict(id=r["id"], role=role, **{k: ta.CODES[v[i]] for k, v in selected[role].items()})
            for i, r in enumerate(rows)
        )
    proof = records.save(a.dest / CHOICES, records.csv_text(records_out))
    receipt = dict(
        protocol=fit.tables.PIN,
        fits=digest(a.reports / fit.RECORD),
        controls=digest(a.reports / "field-full.json"),
        estimates=digest(a.reports / fit.inputs.NAME),
        code={
            Path(p).name: digest(Path(p))
            for p in (
                __file__,
                pick.__file__,
                pick.static.__file__,
                pick.static.base.__file__,
                compare.__file__,
            )
        },
        policies=list(selected["test"]),
        order={role: fingerprint([r["id"] for r in rows]) for role, rows in results.items()},
        choices=proof,
        exports=exports,
        tolerance=original.TOLERANCE,
        validation=compare.score(a, results["validation"], selected["validation"]),
    )
    panel.source.write_once(a.dest / OUTPUT, receipt)
    for k, r in receipt["validation"]["all"].items():
        if k.count(".") <= 1:
            print(k, r["mean"], r["perfect"], r["distinct"])
    print(len(records_out), len(selected["test"]), proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    fit.options(p)
    p.add_argument("--dest", type=Path, default=fit.base.fit.REPORTS)
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    a = p.parse_args()
    if any(
        a.weights.resolve().is_relative_to(d.resolve()) for d in (a.dest, a.reports, a.cache, a.out)
    ):
        p.error("Export weights to a separate directory")
    fit.base.fit.prepare()
    run(a)
