"""Serialize and restore all proposed carbon movements and tested drawings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import balanced_gears as api

from . import elastic_points as p
from . import rim_drawings as bases
from .body_archive import BOOL, FLOAT, INT, LONG, SITES, TEXT, compressed, encoded, read

RECORDS = pa.schema(dict(name=TEXT, record_json=TEXT))
ATTEMPTS = pa.schema(
    dict(
        index=INT,
        carbon_sha256=TEXT,
        mask=TEXT,
        cut=pa.list_(SITES),
        fill=SITES,
        excluded=TEXT,
        combined_A=FLOAT,
        mass_mDa=LONG,
        composition=SITES,
        follower=TEXT,
        atoms=INT,
        shaft_A=FLOAT,
        near_shaft=BOOL,
        interior_A=FLOAT,
        spring_A2=FLOAT,
        error=TEXT,
    )
)
TRIALS = p.TRIALS
for key, kind in [("mask", INT), ("diameter_A", FLOAT), ("follower", TEXT), ("field", TEXT)]:
    TRIALS = TRIALS.append(pa.field(key, kind))
READINGS = p.READINGS.append(pa.field("audit_json", TEXT))
ROOTS = dict(
    chains="five-chains",
    compact="balanced-rim",
    forces="force-choices",
    pairs="paired-chains",
    transfer="two-rims",
)
GROUPS = dict(
    chains="five-chains-results",
    compact="balanced-rim",
    forces="force-choices",
    pairs="paired-chains",
    transfer="two-rims",
)


def plans():
    return {k: p.report(key) for k, key in api.PLANS.items()}


def settings():
    return {name: read(p.C / (name + ".json")) for name in api.RULES}


def dictionary(content):
    return pa.Table.from_pylist(
        [dict(name=k, record_json=encoded(v)) for k, v in content.items()], schema=RECORDS
    )


def attempts(choices):
    original = compressed(p.R / "balanced-rim-cuts.json.gz", 12_000_000)
    records = []
    for i, d in enumerate(original):
        row = {k: v for k, v in d.items() if k != "drawing"}
        records.append(dict(index=i, **row, **d.get("drawing", {})))
    table = pa.Table.from_pylist(records, schema=ATTEMPTS)
    raw = table.to_pylist()
    if [api.candidate(v, i) for i, v in enumerate(raw)] != original:
        raise ValueError("Lossy attempt table")
    return table, api.inventory(raw, choices)


def stock():
    base, changes = bases.stock()
    edits = pa.Table.from_pylist(
        [v for v in changes.to_pylist() if v["mask"] in api.TOOTH], schema=bases.EDITS
    )
    return base, edits


def tables():
    base, edits = stock()
    yield "rotors", "geometry", base
    yield "edits", "geometry", edits
    yield "rules", "settings", dictionary(settings())
    yield "plans", "selection", dictionary(plans())
    yield "attempts", "compact", attempts(plans())[0]


def profiles(choices):
    original = p.report("small-rim-plan")["drawings"]
    masks = api.subsets(choices["chains"])
    result = {}
    for label, name in zip(api.SHAPES[:4], api.rims.BODIES, strict=True):
        result[label] = (963, original["963." + name]["deleted_carbon_ids_963"])
    for name, key in (("traded", "-----"), ("reinforced", "ABCDE")):
        result[name] = (963, masks[key]["body_carbons"])
    result["small"] = (975, original["975." + api.rims.BODY]["deleted_carbon_ids_963"])
    return result


def layouts(choices, small):
    for uid, row in sorted(choices["chains"]["finalists"].items()):
        body = row["body"]
        yield (
            "chains",
            uid,
            963,
            body["body_carbons"],
            "original",
            body["pair_mDa"],
            None,
            {"subset": row["mask"]},
        )
    for uid, row in sorted(choices["compact"]["finalists"].items()):
        plan = choices["compact"]
        roles = [
            f"{k}.{metric}"
            for k, pair in plan["pairs"].items()
            for metric in ("spring", "shaft")
            if pair[metric] == uid
        ]
        controls = [k for k, x in plan["controls"].items() if x == uid]
        yield (
            "compact",
            uid,
            975,
            small[uid],
            "original",
            row["mass_mDa"],
            row["follower"],
            dict(controls=controls, roles=roles, **row),
        )
    full = choices["chains"]["finalists"]
    for name in api.PAIRS:
        pair = choices["pairs"]["drawings"][name]
        entry = full[pair["carbon_sha256"]]["body"]
        for field in api.FIELDS:
            yield (
                "pairs",
                field + "." + name,
                963,
                entry["body_carbons"],
                field,
                pair["mass_mDa"],
                pair["follower"],
                dict(gear=name, chains=pair["mask"]),
            )
    transfer = choices["transfer"]
    for field, name in transfer["order"]:
        rec = transfer["drawings"][name]
        yield (
            "transfer",
            field + "." + name,
            rec["mask"],
            transfer["cuts"][rec["body"]],
            field,
            rec["mass_mDa"],
            rec["follower"],
            dict(gear=name, **rec),
        )
    force = choices["forces"]
    for name, (mask, ids) in profiles(choices).items():
        info = force["drawings"][name]
        for field in api.FIELDS:
            yield (
                "forces",
                field + "." + name,
                mask,
                ids,
                field,
                info["mass_mDa"],
                info["follower"],
                dict(gear=name),
            )


def drawings(stock, choices, small):
    """Independently re-cut using intact carbon IDs and verify the source of every cap."""
    from . import balanced_rim as b

    live = b.stock()
    _, reference = bases.d.c.stock()
    if (
        api.stamp(stock.driver) != choices["compact"]["driver"]
        or api.stamp(stock.driver) != choices["forces"]["driver"]
    ):
        raise ValueError("Different driver")
    seen = set()
    for study, uid, mask, ids, field, mass, expected, details in layouts(choices, small):
        stamp = api.five.r.stamp(ids)
        if study not in api.FIELDS_STUDIES and stamp != uid:
            raise ValueError("Different restored chains")
        drawing = stock.build(uid, mask, ids)
        part = drawing.mesh.follower
        frozen = api.stamp(part)
        if expected and expected != frozen:
            raise ValueError("Different follower")
        if drawing.pair_mDa != mass:
            raise ValueError("Changed mass")
        if frozen not in seen:
            bases.verify_sources(stock.original, drawing)
            if ids:
                rebuilt = (
                    live.make(np.asarray(ids)) if mask == 975 else reference.build(np.asarray(ids))
                )
                if frozen != bases.d.f.signature(rebuilt.part):
                    raise ValueError("Different carbon network")
            seen.add(frozen)
        yield dict(
            id=uid,
            study=study,
            mask=mask,
            field=field,
            fixture="rigid",
            arcs=[],
            body_carbons=ids,
            carbon_sha256=stamp,
            pair_mDa=mass,
            sites=len(part.atoms),
            follower=frozen,
            diameter_A=2 * part.radius,
            metadata_json=encoded(details),
        )


def records(study):
    if study == "chains":
        data = p.report("five-chains-loads")
        return (
            data["trials"],
            p.report("five-chains-audit")["comparison"]["drawings"],
            data["judgments"],
        )
    if study == "compact":
        data = p.report("balanced-rim-loads")
        return (
            compressed(p.R / "balanced-rim-loads.json.gz", 12_000_000),
            p.report("balanced-rim-audit")["comparison"]["drawings"],
            data["judgments"],
        )
    if study in api.FIELDS_STUDIES:
        prefix = GROUPS[study]
        source = compressed(p.R / (prefix + ".json.gz"), 12_000_000)
        raw = {k + "." + name: t for k, g in source.items() for name, t in g.items()}
        results = p.report(prefix)["measurements" if study == "transfer" else "drawings"]
        scores = {k + "." + name: t["grade"] for k, g in results.items() for name, t in g.items()}
        return raw, p.report(prefix + "-audit")["records"], scores
    raise ValueError("Wrong experiment")


def example(drawing, t, checks, result, offset, rule):
    study, uid = drawing["study"], drawing["id"]
    trial = dict(
        **drawing,
        planned=9,
        offset=offset,
        saved=len(t["readings"]),
        failure=t["failure"],
        finish_json=None,
        result_json=encoded(result),
    )
    readings = []
    files = []
    for i, (obs, proof) in enumerate(zip(t["readings"], checks, strict=True)):
        if proof["index"] != i:
            raise ValueError("Wrong endpoint audit")
        row = p.sample(uid, i, (str(i), None, api.e.CYCLE[i]), obs)
        readings.append(dict(**row, audit_json=encoded(proof)))
        name = (
            str(i) + ".bin" if study in api.FIELDS_STUDIES else "updated-240317." + str(i) + ".bin"
        )
        files.append(Path(ROOTS[study]) / uid / name)
    if api.raw(trial, readings) != t or api.regrow_results.assess(rule, t) != result:
        raise ValueError("Changed measurements or judgment")
    return p.TestRun(trial, readings, files)


def runs(drawings, study):
    data, audits, grades = records(study)
    ids = [r["id"] for r in drawings if r["study"] == study]
    if not (len(ids) == api.COUNTS[study] and set(ids) == set(data) == set(audits) == set(grades)):
        raise ValueError("Incomplete trial inventory")
    first = 0
    rule = settings()["compliance"]
    for row in drawings:
        if study == row["study"]:
            uid = row["id"]
            entry = example(row, data[uid], audits[uid], grades[uid], first, rule)
            first += entry.trial["saved"]
            yield entry


def measurements(entries):
    a = pa.Table.from_pylist([r.trial for r in entries], schema=TRIALS)
    b = pa.Table.from_pylist([q for r in entries for q in r.scalar], schema=READINGS)
    if a.to_pylist() != [r.trial for r in entries] or b.to_pylist() != [
        q for r in entries for q in r.scalar
    ]:
        raise ValueError("Changed table fields")
    return a, b
