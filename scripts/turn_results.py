"""Evaluate previously fixed first choices on the Full Turns test, including paired gains."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cycle_trials as tables
import numpy as np
import pyarrow.parquet as pq
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_metrics as tm
from nanollm.gears.tournament import fingerprint

menu = store.menu
panel = menu.panel
VAR = menu.CONFIG.with_name("turn-variation.json")
MAIN = ("short.sft", "short.league", "short.transfer", "full.sft", "full.league", "full.direct")
FIXED = ("center", "base", "short_delivery", "short_league", "v1")
WORK = ("load_work_ev", "positive_work_ev", "net_work_ev")


def verify_rows(rows):
    cells = tm.cells(rows)
    spec = menu.settings()[0]["test"]
    reserved = np.array([r["cohort"] == "reserved" for r in rows])
    if (
        len(rows) != ta.SIZES["test"]
        or len(cells) != spec["cells"]
        or sum(reserved) != spec["remaining"]
        or any(r["cohort"] not in ("earlier", "reserved") for r in rows)
    ):
        raise ValueError("Unexpected test partition")
    for members in cells.values():
        if sorted(rows[i]["position"] for i in members) != list(range(1, len(members) + 1)):
            raise ValueError("Missing or repeated position")
        for i in members:
            if reserved[i] != (rows[i]["position"] > spec["skip"]):
                raise ValueError("Changed reservation")
    order = panel.read(store.sim.RECEIPT)["splits"]["test"]
    if order["final"] != fingerprint(
        sorted(rows[i]["id"] for i in np.flatnonzero(reserved))
    ) or order["roles"]["test"]["order"] != fingerprint([r["id"] for r in rows]):
        raise ValueError("Changed test requests")
    return reserved


def original(root, cfg, rows):
    doc = panel.read(root / "full-choices.json")
    if (
        doc["protocol"] != digest(store.POLICY)
        or doc["fits"] != digest(root / "full-fits.json")
        or doc["validation"] != digest(root / "full-validation.json")
        or doc["v1"] != cfg["selected"]
        or doc["script"] != digest(Path(__file__).with_name("turn_choices.py"))
    ):
        raise ValueError("Changed choice inputs")
    approved = [f"full.league.{s}" for s in cfg["seeds"]]
    if doc["selected"] != max(approved, key=lambda k: doc["validation_scores"][k]["mean"]):
        raise ValueError("Wrong validation selection")
    expected = list(FIXED) + list(MAIN) + [f"{k}.{s}" for k in MAIN for s in cfg["seeds"]]
    items = doc["requests"]
    if [e["id"] for e in items] != [r["id"] for r in rows] or any(
        set(e["choices"]) != set(expected) for e in items
    ):
        raise ValueError("Incomplete decisions")
    choices = {k: tm.picks(rows, {e["id"]: e["choices"][k] for e in items}) for k in expected}
    choices["export"] = choices[doc["selected"]]
    return choices, doc["selected"]


def variant(root, stage, rows, canonical):
    doc = panel.read(root / f"variation-{stage}.json")
    if (
        doc["protocol"] != digest(VAR)
        or doc["stage"] != stage
        or doc["source"] != digest(root / f"variation-{stage}-fits.json")
        or doc["script"] != digest(Path(__file__).with_name("variation_choices.py"))
    ):
        raise ValueError("Different adaptation")
    table = tables.read(root / f"variation-{stage}-choices.csv.gz", doc["csv"])
    items = [r for r in tables.rows(table) if r["role"] == "test"]
    if (
        len(items) != len(rows)
        or [r["id"] for r in items] != [r["id"] for r in rows]
        or set(items[0]) != {"role", "id", *doc["validation"]}
    ):
        raise ValueError("Unexpected experiment table")
    choices = {k: tm.picks(rows, {q["id"]: q[k] for q in items}) for k in doc["validation"]}
    for k, v in choices.items():
        if k.startswith("raw.delivery.") and not k.endswith(".constant"):
            ref = k.replace("raw.delivery.", stage + ".")
            if not np.array_equal(v, canonical[ref]):
                raise ValueError("Changed baseline")
        elif k.endswith(".constant") and np.any(
            v != ta.CODES.index(doc["modal"][k.removesuffix(".constant")])
        ):
            raise ValueError("Changed fixed control")
    return choices


def test_data(a):
    r = a.reports
    short = panel.read(r / "full-short.json")
    long = panel.read(r / "full-test.json")
    meta = panel.read(r / "full-states.json")
    if any(x["protocol"] != digest(store.POLICY) for x in (short, long, meta)):
        raise ValueError("Wrong label protocol")

    def read(doc, name):
        return store.load(a.cache, "test", name, doc["roles"]["test"][name])

    rows = tuple(read(meta, "prompts").to_pylist())
    ids = [q["id"] for q in rows]
    reserved = verify_rows(rows)
    cfg = store.settings()
    main, selection = original(r, cfg, rows)
    controls = {stage: variant(r, stage, rows, main) for stage in ("short", "full")}
    # All policy decisions checked above before looking up outcomes.
    s = ta.unpack("short", read(short, "short"), ids)
    v = ta.unpack("cycles", read(long, "cycles"), ids)
    dest = store.path(a.cache, "test", "motions")
    if (
        digest(dest) != long["motions"]["sha256"]
        or long["plan"]["schedule"] != store.sim.PIN
        or long["script"] != digest(Path(__file__).with_name("turn_labels.py"))
    ):
        raise ValueError("Wrong physical evidence")
    t = pq.read_table(dest)
    ix = v["motion"]
    if (
        t.num_rows != long["motions"]["rows"]
        or np.max(ix) >= t.num_rows
        or np.unique(ix).size != t.num_rows
    ):
        raise ValueError("Missing physical trials")
    work = {k: t[k].to_numpy()[ix] for k in WORK}
    if not np.array_equal(
        np.where(v["passed"], t["delivery_fraction"].to_numpy()[ix], 0), v["delivery"]
    ):
        raise ValueError("Delivery changed")
    return rows, reserved, main, selection, controls, s, v, work, t


def assess_failures(rows, v, t):
    ix = v["motion"]

    def col(name):
        return t[name].to_numpy()[ix]

    limit = np.asarray([json.loads(r["details"])["support"] for r in rows])[:, None, None]
    status = np.asarray(t["status"].to_pylist())
    end = (status == "completed")[ix]
    err = col("energy_error_fraction")
    d = col("delivery_fraction")
    good = np.isfinite(d) & (d >= 0) & (err <= 0.005) & (d <= 1 + 2 * err + 1e-8)
    reasons = {k: (status == k)[ix] for k in sorted(set(status)) if k != "completed"}
    reasons.update(
        balance=end & ~good,
        clearance=end & ~(col("min_r_over_sigma") >= 0.68),
        support=end & ~(col("peak_reaction_nn") <= limit),
        ratio=end & ~(np.abs(col("ratio_fraction") - 1) <= 0.05),
        phase=end & ~(col("peak_phase_teeth") <= 0.3),
    )
    if not np.array_equal(v["passed"], ~np.logical_or.reduce(list(reasons.values()))):
        raise ValueError("Cannot account for every failed grade")
    return reasons


def subset(rows, data, idx):
    return ta.Game(tuple(rows[i] for i in idx), data["delivery"][idx], data["passed"][idx])


def compact(game, pick):
    key = tm.choices(game, pick)
    passed, y = game.passed[key], game.delivery[key]
    return dict(
        n=len(game),
        passes=int(passed.sum()),
        perfect=int(passed.all(-1).sum()),
        mean=float(y.mean()),
        conditional=tm.average(y[passed]),
    )


def by_mesh(rows, data, take, policies, reasons):
    labels = np.asarray([r["mesh"] for r in rows])
    result = {}
    for mesh in sorted(set(labels[take])):
        idx = take[labels[take] == mesh]
        game = subset(rows, data, idx)
        stats = {}
        for name, pick in policies.items():
            decisions = pick[idx]
            stats[name] = dict(
                **compact(game, decisions),
                failures={k: int(v[idx, decisions].sum()) for k, v in reasons.items()},
            )
        result[mesh] = dict(baselines=tm.baseline(game), policies=stats)
    return result


def panel_scores(rows, data, take, policies, pairs, work, cfg, *, reasons=None):
    game = subset(rows, data, take)
    p = tm.Panel.create(game, cfg, work={k: v[take] for k, v in work.items()})
    outputs = {k: z[take] for k, z in policies.items()}
    result = dict(
        baselines=tm.baseline(game),
        cells=[[*k, len(v)] for k, v in p.groups.items()],
        scores={k: p.summary(z) for k, z in outputs.items()},
        paired=[
            dict(left=left, right=right, **p.compare(outputs[left], outputs[right]))
            for left, right in pairs
        ],
    )
    if reasons is not None:
        result["by_mesh"] = by_mesh(rows, data, take, policies, reasons)
    return result


def retained(choices, spec):
    """Preserve each seed's scores. The prespecified comparisons use probability ensembles."""
    models = [
        f"{feature}.{target}.{step}"
        for feature in spec["conditions"]
        for target in spec["objective"]
        for step in spec["steps"]
    ]
    models.extend([k + ".constant" for k in models])
    models.extend(["training_mean", "training_pass", "training_utility"])
    if "validation_mode_seen" in choices:
        models.append("validation_mode_seen")
    return {k: choices[k] for k in models}


def old_panels(root, rows, test, records):
    """Cross-check all identical requests. Separate the editor's distinct requests."""
    index = {row["id"]: i for i, row in enumerate(rows)}
    tokens = records["token"].to_pylist()
    status = records["status"].to_pylist()
    path = root / "shortlist-grades.csv.gz"
    seen = set()
    ids = set()
    for e in tables.rows(tables.read(path, digest(path))):
        if e["condition"] == "half_step":
            continue
        if e["admissible"] not in ("true", "false"):
            raise ValueError("Wrong earlier flag")
        i = index[e["id"]]
        ids.add(i)
        at = (i, ta.CODES.index(e["code"]), ta.CASES.index(e["condition"]))
        motion = test["motion"][at]
        if (
            rows[i]["cohort"] != "earlier"
            or at in seen
            or tokens[motion] != e["token"]
            or status[motion] != e["status"]
            or (e["admissible"] == "true") != test["passed"][at]
            or float(e["credited_delivery"]) != test["delivery"][at]
        ):
            raise ValueError("Incompatible earlier trial")
        seen.add(at)
    if len(ids) != 96 or len(seen) != 1107 * 4:
        raise ValueError("Incomplete shortlist panel")
    # The independent revision study has no shared prompts but does share physical setups.
    editor = panel.read(root / "revision-transfer.json")["requests"]
    if {r["id"] for r in editor} & set(index) or len(editor) != 192:
        raise ValueError("Wrong editor cohort")
    other = root / "revision-motion.csv.gz"
    old = {r["token"]: r for r in tables.rows(tables.read(other, digest(other)))}
    common = set(old) & set(tokens)
    if len(common) != 8339 or len(old) != 8791:
        raise ValueError("Wrong overlap with editor study")
    for batch in records.to_batches(max_chunksize=512):
        for r in batch.to_pylist():
            key = r["token"]
            if key in common:
                ref = {
                    k: (
                        None
                        if v == ""
                        else v
                        if k in {"token", "mesh", "reason", "status"}
                        else json.loads(v)
                    )
                    for k, v in old[key].items()
                }
                if ref != r:
                    raise ValueError("Changed measurement on a shared setting")

    return dict(
        shortlist=dict(sha256=digest(path), requests=len(ids), grades=len(seen)),
        editor=dict(
            sha256=digest(other),
            requests=len(editor),
            shared_requests=0,
            shared_settings=len(common),
        ),
    )


def study(a):
    cfg = store.settings()["selection"]
    variant_spec = panel.read(VAR)
    rows, reserved, main, selection, controls, short, test, work, table = test_data(a)
    reasons = assess_failures(rows, test, table)
    pins = (
        "full-choices.json",
        "full-test.json",
        "full-fits.json",
        "full-short.json",
        "variation-full.json",
        "variation-short.json",
    )
    summary = dict(
        protocol=digest(store.POLICY),
        source=digest(Path(__file__)),
        metrics=digest(Path(tm.__file__)),
        receipts={n: digest(a.reports / n) for n in pins},
        export=selection,
        cohorts={},
        earlier=old_panels(a.reports, rows, test, table),
    )
    primary = cfg["primary"]
    for label, take in (("reserved", np.flatnonzero(reserved)), ("all", np.arange(len(rows)))):
        comparisons = [
            primary,
            ["full.league", "full.direct"],
            ["full.league", "short.league"],
            ["full.league", "v1"],
            ["short.transfer", "short.league"],
        ]
        original_results = panel_scores(
            rows, test, take, main, comparisons, work, cfg, reasons=reasons
        )
        variation = {}
        for stage, outcomes, budget, title in (
            ("full", test, work, "full_to_full"),
            ("short", test, work, "short_to_full"),
            ("short", short, {}, "short_to_short"),
        ):
            arms = controls[stage]
            use = retained(arms, variant_spec)
            data = panel_scores(rows, outcomes, take, use, variant_spec["contrasts"], budget, cfg)
            raw = subset(rows, outcomes, take)
            data["individual"] = {k: compact(raw, v[take]) for k, v in arms.items() if k not in use}
            data["by_mesh"] = by_mesh(rows, outcomes, take, use, {})
            variation[title] = data
        summary["cohorts"][label] = dict(original=original_results, variation=variation)
        print(label, original_results["paired"][0]["delivery"], flush=True)
    panel.source.write_once(a.dest, summary)
    print(digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=menu.REPORTS)
    p.add_argument("--dest", type=Path, default=menu.REPORTS / "full-evaluation.json")
    study(p.parse_args())
