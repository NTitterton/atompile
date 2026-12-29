"""Restore typed trials, signed branches, stopped points and spring menus."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from atompile import rim_edits as edits
from atompile import rim_responses as api
from atompile.fetch import digest

from . import elastic_points as p
from .body_archive import BOOL, FLOAT, INT, LONG, SITES, TEXT, compressed, encoded, read

TRIALS = p.TRIALS.append(pa.field("stops_json", TEXT))
READINGS = p.READINGS.append(pa.field("start", TEXT)).append(pa.field("audit_json", TEXT))
PARENTS = pa.schema(
    dict(
        name=TEXT,
        carbon_sha256=TEXT,
        body_carbons=SITES,
        counts=SITES,
        pair_mDa=LONG,
        spring_A2=FLOAT,
    )
)
STEPS = pa.schema(
    dict(
        name=TEXT,
        phase=TEXT,
        index=INT,
        start=TEXT,
        spring_A2=FLOAT,
        inventory_json=TEXT,
        offset=LONG,
        solves=INT,
        winner=INT,
    )
)
PROPOSALS = pa.schema(
    dict(
        name=TEXT,
        phase=TEXT,
        step=INT,
        index=INT,
        start=TEXT,
        end=TEXT,
        remove=SITES,
        fill=pa.list_(SITES),
        added_mDa=LONG,
        estimate_A2=FLOAT,
        child_A2=FLOAT,
        error=TEXT,
        selected=BOOL,
    )
)
HISTORY = pa.schema(dict(history_sha256=TEXT, nominees_json=TEXT))
RULES = pa.schema(dict(study=TEXT, settings_json=TEXT))
FILES = ("compliance", "sector-flex", "rim-recovery", "reinforce", "reinforce-guard", "rim-arcs")


def settings():
    return {k: read(p.C / (k + ".json")) for k in FILES}


def proposals():
    plan = p.report("reinforce")
    source = compressed(p.R / "reinforce.json.gz", 15_000_000)
    parents, steps, options = [], [], []
    for name, tree in sorted(source.items()):
        parents.append(dict(name=name, **tree["start"], spring_A2=tree["spring_A2"]))
        for phase in edits.PHASES:
            for i, step in enumerate(tree[phase]):
                steps.append(
                    dict(
                        name=name,
                        phase=phase,
                        index=i,
                        start=step["start"],
                        spring_A2=step["spring_A2"],
                        inventory_json=encoded(step["menu"]),
                        offset=len(options),
                        solves=len(step["solves"]),
                        winner=step["winner"],
                    )
                )
                for j, proposal in enumerate(step["solves"]):
                    options.append(
                        dict(
                            name=name,
                            phase=phase,
                            step=i,
                            index=j,
                            start=step["start"],
                            end=proposal["carbon_sha256"],
                            child_A2=proposal["score_A2"],
                            error=proposal["error"],
                            selected=step["winner"] == j,
                            **proposal["move"],
                        )
                    )
    data = [
        pa.Table.from_pylist(rows, schema=schema)
        for rows, schema in [(parents, PARENTS), (steps, STEPS), (options, PROPOSALS)]
    ]
    history, summary = edits.restore(
        settings()["reinforce"], *(table.to_pylist() for table in data)
    )
    if (
        history != source
        or edits.policy.fingerprint(history) != plan["history"]
        or any(plan[k] != v for k, v in summary.items())
    ):
        raise ValueError("Cannot restore selection")
    data.append(
        pa.Table.from_pylist(
            [dict(history_sha256=plan["history"], nominees_json=encoded(summary))], schema=HISTORY
        )
    )
    for name, t in zip(("parents", "steps", "proposals", "history"), data, strict=True):
        yield name, "search", t


def build(
    study, name, arcs, body, sites, metadata, points, files, expected, *, failure=None, stops=None
):
    ids = body["body_carbons"]
    if (
        ids != sorted(set(ids))
        or not ids
        or edits.policy.stamp(ids) != body["carbon_sha256"]
        or sites < 1
        or body["pair_mDa"] <= 0
        or len(set(files)) != len(files)
        or len({str(f) for f in files.values()}) != len(files)
        or set(files) != set(points)
    ):
        raise ValueError("Invalid atomic inventory")
    trial = dict(
        id=name,
        study=study,
        fixture="rigid" if study in api.RIGID else "local",
        arcs=arcs,
        body_carbons=ids,
        carbon_sha256=body["carbon_sha256"],
        pair_mDa=body["pair_mDa"],
        sites=sites,
        offset=0,
        saved=len(files),
        failure=failure,
        finish_json=None,
        result_json=encoded(expected),
        metadata_json=encoded(metadata),
        stops_json=encoded(stops or {}),
    )
    trial["planned"] = len(api.schedule(trial))
    sequence = api.selected(trial)
    if {v[0] for v in sequence} != set(points):
        raise ValueError("Missing states")
    records = []
    paths = []
    for i, (tag, sector, load, start) in enumerate(sequence):
        obs, audit = points[tag]
        value = p.sample(name, i, (tag, sector, load), obs)
        records.append(
            dict(**value, start=start, audit_json=encoded(audit) if audit is not None else None)
        )
        paths.append(files[tag])
    if api.grade(trial, records, settings()) != expected:
        raise ValueError("New tables changed a grade")
    return p.TestRun(trial, records, paths)


def cycles(wide):
    original = p.report("reinforce-loads")
    finals = p.report("reinforce")["finalists"]
    if wide:
        study, folder = "travel", "reinforce-guard"
        source = p.report("reinforce-guard")
        grades = {uid: v["judgment"] for uid, v in source["comparisons"].items()}
        audits = source["audit"]["comparison"]["drawings"]
    else:
        study, folder = "reinforce", "reinforced-states"
        source = original
        grades = source["judgments"]
        audits = p.report("reinforce-audit")["comparison"]["drawings"]
    if set(grades) != set(audits) or set(grades) != set(source["trials"]):
        raise ValueError("Unmatched force proof")
    for uid, trial in sorted(source["trials"].items()):
        label = original["drawings"][uid]
        body = finals[uid]["body"]
        if uid != body["carbon_sha256"] or label["pair_mDa"] != body["pair_mDa"]:
            raise ValueError("Different nomination")
        values = {
            str(i): pair for i, pair in enumerate(zip(trial["readings"], audits[uid], strict=True))
        }
        files = {k: Path(folder) / uid / f"{label['key']}.{k}.bin" for k in values}
        meta = dict(
            slots=label["slots"],
            spring_A2=finals[uid]["spring_A2"],
            limit_mdeg=api.ANGULAR_LIMIT if wide else 500,
        )
        yield build(
            study,
            uid,
            [],
            body,
            label["atoms"],
            meta,
            values,
            files,
            grades[uid],
            failure=trial["failure"],
        )


def unloading(study):
    header = p.report("rim-release-plan")["records"]
    audits = p.report("rim-release-audit")["states"]
    grades = p.report("rim-recovery")["outcomes"][study]["results"]
    for run in p.sectors(study == "restarted"):
        t = run.trial
        uid = t["id"]
        key = study + "." + uid
        entry = header[key]
        values, files, stops = {}, {}, {}
        if t["failure"]:
            if entry != {"failure": t["failure"]} or key in audits or grades[uid] is not None:
                raise ValueError("Unmatched stopped source")
        else:
            proofs = audits[key]
            if set(entry["states"]) != set(proofs) or entry["carbon"] != t["carbon_sha256"]:
                raise ValueError("Unexpected loaded states")
            for row, path in zip(run.scalar, run.files, strict=True):
                tag = row["step"]
                if tag == "graph":
                    continue
                stamp = entry["zero"] if tag == "zero" else entry["states"][tag]
                if stamp != row["state_sha256"]:
                    raise ValueError("Different initial condition")
                values[tag] = (api.e.observation(row, False), None)
                files[tag] = path
                if tag == "zero":
                    continue
                name = tag + ".off"
                off = proofs[tag]
                if off["failure"] is not None:
                    if off["record"] is not None or off["audit"] is not None:
                        raise ValueError("Unexpected state after stop")
                    stops[name] = off["failure"]
                else:
                    values[name] = (off["record"], off["audit"])
                    files[name] = Path("release-rim") / key / (tag + ".bin")
        yield build(
            study,
            uid,
            t["arcs"],
            t,
            t["sites"],
            dict(source=t["study"], id=uid),
            values,
            files,
            grades[uid],
            failure=t["failure"],
            stops=stops,
        )


def branches(entry):
    yield "zero", entry["zero"]
    for name, value in entry["loads"].items():
        if entry["zero"]["failure"] is None:
            yield name, value
        elif value["record"] is not None or value["release"] is not None:
            raise ValueError("Missing common zero")
        if value["release"] is not None:
            yield name + ".off", value["release"]


def arcs():
    raw = p.R / "rim-arcs.json.gz"
    config = p.report("rim-arcs-plan")
    source = compressed(raw, 15_000_000)
    grades = p.report("rim-arcs")
    prior = next(case.trial for case in p.lighter() if case.trial["id"] == "240317-refresh-296")
    finals = p.report("reinforce")["finalists"]
    if (
        digest(raw) != grades["raw"]
        or digest(p.R / "rim-arcs-plan.json") != grades["plan"]
        or any(grades[k] != v for k, v in api.rim_arcs.report(source, config["limits"]).items())
    ):
        raise ValueError("Different load map")
    for name in api.rim_arcs.BODIES:
        rec = config["roster"][name]
        uid = rec["identity"]
        body = prior if name == "previous" else finals[uid]["body"]
        if uid != body["carbon_sha256"] or rec["pair_mDa"] != body["pair_mDa"]:
            raise ValueError("Wrong local drawing")
        location = Path("rim-arcs") / "first" / name
        values, files, stops = {}, {}, {}
        for tag, data in branches(source[name]):
            if data["failure"] is None:
                values[tag] = (data["record"], data["audit"])
                files[tag] = location / (tag + ".bin")
            else:
                stops[tag] = data["failure"]
        yield build(
            api.ARC,
            name,
            list(api.rim_arcs.ARCS),
            body,
            rec["atoms"],
            dict(signature=rec["signature"]),
            values,
            files,
            grades["grades"][name],
            stops=stops,
        )


def runs(study):
    if study not in api.STUDIES:
        raise ValueError("Unknown study")
    if study in api.RIGID:
        stream = cycles(study == "travel")
    elif study in api.PREVIOUS:
        stream = unloading(study)
    else:
        stream = arcs()
    offset = 0
    seen = set()
    for entry in stream:
        t = entry.trial
        if t["id"] in seen or t["study"] != study:
            raise ValueError("Duplicate trial")
        seen.add(t["id"])
        t["offset"] = offset
        offset += t["saved"]
        yield entry
    if len(seen) != api.COUNTS[study]:
        raise ValueError("Unexpected trial count")


def measurements(series):
    records = pa.Table.from_pylist([c.trial for c in series], schema=TRIALS)
    values = pa.Table.from_pylist([row for c in series for row in c.scalar], schema=READINGS)
    return records, values
