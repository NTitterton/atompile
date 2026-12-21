"""Join mechanical readings to reserved requests and make portable full-cycle test tables."""

from __future__ import annotations

import csv
import gzip
import io
import json
from dataclasses import fields
from types import SimpleNamespace

import check_cycles as checks
import cycle_panel as panel
import robust_package as package
import robust_results as grading
import robust_turns as rt

from atompile.fetch import digest
from nanollm.gears import transfer
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import MovingBrief

DECISIONS = "cycle-proposals.csv.gz"
READINGS = "cycle-motions.csv.gz"
CASES = ("nominal", "near", "far", "reverse")
FINE = "half_step"
BRIEF = [f.name for f in fields(MovingBrief)]


def csv_text(rows):
    buffer = io.StringIO()
    items = iter(rows)
    first = next(items)
    writer = csv.DictWriter(buffer, list(first), lineterminator="\n")
    writer.writeheader()

    def put(r):
        if r.keys() != first.keys():
            raise ValueError("Changed fields in table")
        writer.writerow(
            {
                k: v if isinstance(v, str) or v is None else json.dumps(v, allow_nan=False)
                for k, v in r.items()
            }
        )

    put(first)
    for row in items:
        put(row)
    return buffer.getvalue()


def rows(text):
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("Missing or repeated field")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("Truncated or surplus fields")
        yield row


def save(path, contents):
    data = contents.encode("utf8")
    if path.exists():
        if gzip.decompress(path.read_bytes()) != data:
            raise ValueError(f"Different experiment at {path}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        with (
            tmp.open("wb") as buf,
            gzip.GzipFile(filename="", fileobj=buf, mode="wb", mtime=0) as gz,
        ):
            gz.write(data)
        tmp.replace(path)
    return digest(path)


def read(path, pin):
    if digest(path) != pin:
        raise ValueError("Modified trial table")
    return gzip.decompress(path.read_bytes()).decode("utf8")


def encode_readings(raw):
    schema = package.SCHEMA["motions"].names
    for k in sorted(raw, key=lambda k: k.token):
        record = package.motion(k, raw[k])
        yield {key: record.get(key) for key in schema}


def decode_readings(text, jobs):
    parsed = {}
    index = {k.token: k for k in jobs}
    for r in rows(text):
        key = index.pop(r["token"], None)
        if key is None or list(r) != package.SCHEMA["motions"].names:
            raise ValueError("Unexpected or duplicate physical run")
        data = {
            k: (
                None
                if v == ""
                else v
                if k in {"token", "mesh", "reason", "status"}
                else json.loads(v)
            )
            for k, v in r.items()
        }
        parsed[key] = checks.measured(data, key)
    if index:
        raise ValueError("Missing motion")
    return parsed


def grade(data, grids, assignments, raw):
    outcomes = {}
    for req in data["requests"]:
        brief = MovingBrief(**req["brief"])
        grid = grids[brief.mesh]
        for code in sorted(set(req["choices"].values())):
            key = req["id"], code
            records = {}
            for case, k in assignments[key].items():
                trial = rt.regrade(raw[k], k, brief, grid.mesh)
                failure = grading.reasons(trial, brief.support)
                records[case] = dict(
                    token=k.token, failed=failure, delivery=grading.delivery(trial), **trial
                )
            expected = CASES + ((FINE,) if req["slot"] == 0 else ())
            if tuple(records) != expected or key in outcomes:
                raise ValueError("Repeated placement or wrong cases")
            outcomes[key] = records
    return outcomes


def encode_proposals(data, outcomes):
    for req in data["requests"]:
        for _, name in panel.policies(data["settings"]):
            code = req["choices"][name]
            records = outcomes[req["id"], code]
            row = dict(
                id=req["id"],
                slot=req["slot"],
                **{field: req["brief"][field] for field in BRIEF},
                policy=name,
                code=code,
                short_pass=req["short"][code],
                short_solvable=req["solvable"],
                passed=sum(records[c]["admissible"] for c in CASES),
                delivery=grading.average([records[c]["delivery"] for c in CASES]),
            )
            for case in (*CASES, FINE):
                r = records.get(case, {})
                for field in ("token", "admissible", "delivery", "status"):
                    row[case + "_" + field] = r.get(field)
                row[case + "_failures"] = " ".join(r.get("failed", []))
            yield row


def decode_proposals(text, meta, cfg):
    requests = {}
    names = [name for _, name in panel.policies(cfg)]
    for r in rows(text):
        i = r["id"]
        b = {k: (r[k] if k in {"mesh", "trial", "goal"} else int(r[k])) for k in BRIEF}
        slot = int(r["slot"])
        solve = json.loads(r["short_solvable"])
        req = requests.setdefault(
            i, dict(id=i, slot=slot, brief=b, choices={}, short={}, solvable=solve)
        )
        code, model = r["code"], r["policy"]
        passed = json.loads(r["short_pass"])
        if (
            req["solvable"] != solve
            or req["brief"] != b
            or req["slot"] != slot
            or model in req["choices"]
            or model not in names
            or code not in transfer.GEAR_ACTIONS
            or passed != req["short"].setdefault(code, passed)
            or (passed and not solve)
        ):
            raise ValueError("Conflicting request or predictions")
        req["choices"][model] = code
    if any(list(q["choices"]) != names for q in requests.values()):
        raise ValueError("Missing policies")
    return dict(requests=list(requests.values()), settings=cfg, **meta)


def virtual_grids():
    grids = {}
    for mesh in transfer.bank.GEARS["test"]:
        a, b = (int(k[1:]) for k in mesh.split("-"))
        grids[mesh] = rt.Grid(
            SimpleNamespace(
                key=mesh, driver=SimpleNamespace(teeth=a), follower=SimpleNamespace(teeth=b)
            ),
            0,
        )
    return grids


def verify_inputs(data, report):
    """Reconstruct simulator inputs from public requests without weights, CAD or solver binaries."""
    spec = data["settings"]["test"]
    trials = panel.read(panel.source.TRANSFER)
    study = panel.read(panel.STUDY)
    hidden = set(panel.read(panel.OLD)["proposals"]) | {
        r["id"] for r in panel.read(panel.PANEL)["panel"]
    }
    proposed = [r["id"] for r in data["requests"]]
    if (
        len(proposed) != len(set(proposed))
        or len(hidden) != 144
        or set(proposed) & hidden
        or fingerprint(sorted(hidden)) != data["excluded"]
        or data["report"] != digest(panel.STUDY)
        or data["predictions"] != study["decisions"]["sha256"]
        or data["test"] != study["heldout"]["drive"]["recipe"]["input_sha256"]
        or data["v1"] != panel.read(panel.source.ORIGINAL)["full_cycles"]["v1"]
        or data["cad"] != panel.CAD
        or data["settings"] != study["cfg"]["protocol"]
        or len(data["requests"]) != spec["cells"] * spec["take"]
    ):
        raise ValueError("Unexpected proposal cohort")
    grids = virtual_grids()
    jobs, first, assignments = panel.tasks(data, grids, trials)
    if panel.identify(data, jobs, first, report["plan"]["compiled"]) != report["plan"]:
        raise ValueError("Motions do not match the sealed schedule")
    return grids, jobs, assignments


def tables(data, raw, outcomes):
    return {
        DECISIONS: csv_text(encode_proposals(data, outcomes)),
        READINGS: csv_text(encode_readings(raw)),
    }


def publish(a):
    data, grids, trials = panel.prepare(a)
    jobs, first, assignments = panel.tasks(data, grids, trials)
    plan = panel.read(a.folder / "plan.json")
    if (
        plan != panel.identify(data, jobs, first, plan["compiled"])
        or plan["context"] != a.folder.name
        or panel.read(a.folder / "requests.json") != data
    ):
        raise ValueError("Mismatched model or physical run")
    raw = {
        k: rt.record(a.folder, plan["context"], k, b, grids[k.mesh].mesh) for k, b in jobs.items()
    }
    outcomes = grade(data, grids, assignments, raw)
    pins = {
        filename: save(a.out / filename, text)
        for filename, text in tables(data, raw, outcomes).items()
    }
    receipt = dict(
        plan=plan,
        inputs={k: v for k, v in data.items() if k not in ("requests", "settings")},
        files=pins,
    )
    return receipt, data, raw, outcomes


def recover(folder, report):
    cfg = panel.source.settings()
    files = report["files"]
    if set(files) != {DECISIONS, READINGS}:
        raise ValueError("Expected the two trial tables")
    contents = {k: read(folder / k, v) for k, v in files.items()}
    data = decode_proposals(contents[DECISIONS], report["inputs"], cfg)
    grids, jobs, assignments = verify_inputs(data, report)
    raw = decode_readings(contents[READINGS], jobs)
    outcomes = grade(data, grids, assignments, raw)
    if tables(data, raw, outcomes) != contents:
        raise ValueError("Cannot reconstruct the grade tables")
    return data, raw, outcomes
