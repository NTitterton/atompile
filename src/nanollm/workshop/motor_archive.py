"""Publish the motor searches, paired hardware tests and one-edit deployments."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa

from atompile import integrity, reassignment
from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.rival import archive, game, package, program
from nanollm.rival import evaluation as ev

from . import constant_results, evidence, experience, study
from . import motor_game as g
from . import motor_live as live
from . import motor_panels as panels
from . import motor_play as play
from . import motor_reassignment as reassign

NAME = "motor-league"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards") / (NAME + ".md")
RECEIPT = Path("reports") / (NAME + "-dataset.json")
PROOF = Path("reports") / (NAME + "-audit.json")
SPLITS = ("train", "validation", "test", "editor", "assignment")
LIMIT = 10_000_000
CASE = pa.string()
INT = pa.int16()
NUM = pa.float64()
METRICS = tuple(
    k
    for k in g.motor.audit.RESULTS
    if k not in ("peak_motor_torque_pn_nm", "rms_motor_torque_pn_nm")
)
FIELDS = (
    "clock",
    "cold",
    "requested_steps",
    "steps",
    "pitches",
    "status",
    "failures",
    "admissible",
    "credit",
)
PARAMETERS = (
    "span_angstrom",
    "axial_angstrom",
    "target_driver_rad_ps",
    "torque_pn_nm",
    "driver_inertia_ev_ps2",
    "follower_inertia_ev_ps2",
    "ideal_work_ev",
    "drag_ev_ps",
    "dt_ps",
)
MEASUREMENTS = pa.schema(
    dict(
        id=CASE,
        candidate=INT,
        case=CASE,
        driver_start=INT,
        clock=INT,
        cold=pa.bool_(),
        requested_steps=pa.int32(),
        steps=pa.int32(),
        pitches=INT,
        **dict.fromkeys(
            (*PARAMETERS, "pitch_ps", "load_pn_nm", "scale", "support_nn", *METRICS), NUM
        ),
        admissible=pa.bool_(),
        credit=NUM,
        failures=pa.list_(CASE),
        reason=CASE,
        status=CASE,
    )
)
PANELS = pa.schema(
    dict(
        id=CASE,
        candidate=INT,
        build=archive.BUILD,
        installation=archive.STRESS,
        grade=NUM,
        passed=INT,
    )
)
MEMBERS = pa.schema(dict(id=CASE, arm=CASE, lane=INT, candidate=INT))
EDITOR = pa.schema(
    dict(
        id=CASE,
        observation=CASE,
        arm=CASE,
        candidate=INT,
        opening=archive.BUILD,
        installation=archive.STRESS,
        prompt=CASE,
        input_tokens=INT,
        diagnosis=INT,
        code=CASE,
        correct_diagnosis=pa.bool_(),
        proposed=archive.BUILD,
        probabilities=experience.DISTRIBUTION,
        passed=INT,
        grade=NUM,
    )
)


def inputs():
    paths = {
        "plan.json": g.CONFIG,
        "repair-training.json": study.CONFIG,
        "fixed-torque.json": g.motor.CONFIG,
        "designer-control.json": play.control.CONFIG,
        "rivals.json": game.CONFIG,
        "repair-league.json": g.motor.permanent.TRAINED,
        "repair-supervised.json": Path("reports/repair-supervised.json"),
        "hardware-selection.json": panels.SEAL,
        "hardware-results.json": panels.REPORT,
        "editor-actions.json": live.SEAL,
        "editor-results.json": live.REPORT,
        "reassignment.json": reassign.CONFIG,
        "assignment-results.json": reassign.REPORT,
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    for arm in g.ARMS:
        paths[arm + ".json"] = g.report(arm)
    return paths


def sources():
    return {k: digest(p) for k, p in inputs().items()}


def files(split):
    """Enumerate paths from the pinned plan only. Frozen shares Motor round zero."""
    cfg = g.settings()
    if split == "train":
        for arm in g.ARMS:
            yield arm, "origin.json"
            yield arm, "summary.json"
            for i in range(int(arm == "frozen"), cfg["search"]["rounds"]):
                for filename in (*play.DATA, "commit.json"):
                    yield arm, f"round-{i:03}/{filename}"
        return
    if split == "assignment":
        for i in range(reassign.NEW_REQUESTS):
            yield "editor", str(ev.record_path(Path("alternative"), i))
        return
    if split == "editor":
        spec = cfg["deployment"]
        for i in range(0, spec["requests"], spec["batch"]):
            yield "editor", str(live.batch_path(Path("."), i))
        stages = {"readings": spec["requests"], "live": spec["requests"]}
    elif split == "validation":
        stages = {"validation": cfg["selection"]["count"]}
    elif split == "test":
        stages = {k: v[0] for k, v in cfg["analysis"]["panels"].items()}
    else:
        raise ValueError("Unknown motor split")
    for name, n in stages.items():
        for i in range(n):
            yield "editor" if split == "editor" else "panels", str(ev.record_path(Path(name), i))


def check_bytes(key, raw):
    if not raw or len(raw) > LIMIT:
        raise ValueError("Missing or oversized measurement record")
    if key.endswith(".json.gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as f:
            message = f.read(LIMIT + 1)
        if len(message) > LIMIT:
            raise ValueError("Oversized compressed measurements")
        wrapper = json.loads(message)
        if set(wrapper) != {"sha256", "data"} or wrapper["sha256"] != fingerprint(wrapper["data"]):
            raise ValueError("Wrong compressed record signature")
    elif not key.endswith(".json") or not isinstance(json.loads(raw), dict):
        raise ValueError("Expected a JSON receipt")
    return hashlib.sha256(raw).hexdigest()


def receipts(root, split):
    data = []
    for study_, key in files(split):
        p = root / study_ / key
        if not p.is_file() or p.is_symlink() or p.stat().st_size > LIMIT:
            raise ValueError("Unexpected evidence file")
        raw = p.read_bytes()
        data.append(dict(study=study_, file=key, sha256=check_bytes(key, raw), raw=raw))
    return pa.Table.from_pylist(data, schema=evidence.SCHEMA)


def restore(root, split, table):
    if table.schema != evidence.SCHEMA:
        raise ValueError("Expected motor receipts")
    allowed = {(study_, key): root / study_ / key for study_, key in files(split)}
    for chunk in table.to_batches(max_chunksize=4):
        for row in chunk.to_pylist():
            k = (row["study"], row["file"])
            if k not in allowed or check_bytes(k[1], row["raw"]) != row["sha256"]:
                raise ValueError("Unexpected or modified receipt")
            path = allowed.pop(k)
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as out:
                out.write(row["raw"])
    if allowed:
        raise ValueError("Incomplete motor receipts")


def measurements(name, idx, rows):
    for case, m in zip(archive.CASES, rows, strict=True):
        request = m["request"]
        yield dict(
            id=name,
            candidate=idx,
            case=case,
            driver_start=request["start"],
            load_pn_nm=request["loads"][0],
            **{k: request[k] for k in ("scale", "pitch_ps", "support_nn")},
            **{k: m[k] for k in (*FIELDS, *PARAMETERS)},
            **{k: m.get(k) for k in (*METRICS, "reason")},
        )


def decisions(arm, ctx):
    record = ctx["round"]
    step = record["step"]
    sampled, selected = ctx["sampled"], record["selected"]
    cfg = g.settings()["search"]
    width = cfg["children"]
    output = defaultdict(list)
    for i, b in enumerate(ctx["parents"]):
        name = f"{arm}.{step:03}.{i:02}"
        s = ctx["stresses"][i]
        group = ctx["opening"][i]
        first = i * width
        if len(set(sampled["lengths"][first : first + width])) != 1:
            raise ValueError("Mismatched prompt lengths")
        fault = record["diagnoses"][i]
        output["decisions"].append(
            dict(
                id=name,
                round=step,
                lane=i,
                parent=asdict(b),
                installation=asdict(s),
                prompt=ctx["messages"][i],
                input_tokens=sampled["lengths"][first],
                diagnosis=fault,
                passed=sum(r["admissible"] for r in group),
                grade=game.grade(group),
                reward=record["open_rewards"][i],
                choice=record["winners"][i],
                selected=asdict(game.Build(*record["retained"][i])),
            )
        )
        output["measurements"].extend(measurements(name, 0, group))
        offers = game.draw(cfg["seed"], 0, step, i, count=cfg["offers"])
        for j, disturbance in enumerate(offers):
            output["offers"].append(
                dict(
                    id=name,
                    offer=j,
                    installation=asdict(disturbance),
                    probability=selected["probabilities"][i][j],
                    selected=selected["sampled"][i] == j,
                )
            )
        for j in range(width):
            q = first + j
            build = ctx["children"][q]
            trials = ctx["replies"][q]
            code = sampled["codes"][q]
            output["replies"].append(
                dict(
                    id=name,
                    candidate=j + 1,
                    code=code,
                    build=asdict(build),
                    correct_diagnosis=None
                    if arm == "known"
                    else program.Edit.parse(code).fault == fault,
                    probabilities=sampled["probabilities"][q],
                    passed=sum(r["admissible"] for r in trials),
                    grade=game.grade(trials),
                    reward=record["rewards"][i][j],
                    advantage=ctx["advantage"][i][j],
                    retained=record["winners"][i] == j + 1,
                )
            )
            output["measurements"].extend(measurements(name, j + 1, trials))
    return {
        name: experience.table(schema, output[name])
        for name, schema in dict(
            decisions=experience.DECISION,
            replies=experience.RESPONSE,
            offers=archive.OFFERS,
            measurements=MEASUREMENTS,
        ).items()
    }


def training(root):
    frames = defaultdict(list)
    for arm in g.ARMS:

        def accept(i, context, which=arm):
            if i == 0 and which == "frozen":
                return
            for name, table in decisions(which, context).items():
                frames[name].append(table)

        summary = play.run(arm, root, portable=True, emit=accept)
        compare_lock(play.read(g.report(arm)), summary)
    result = {k: pa.concat_tables(v) for k, v in frames.items()}
    if len(result["measurements"]) != g.settings()["search"]["new_launches"]:
        raise ValueError("Missing motor searches or duplicate shared launches")
    return result


def trial_id(stage, i):
    return f"{stage}.{i:04}"


def panel_tables(plan, rows):
    values = defaultdict(list)
    for i, (case, group) in enumerate(zip(plan["cases"], rows, strict=True)):
        name = trial_id(plan["stage"], i)
        stress = game.Installation(*case["installation"])
        for arm, positions in case["groups"].items():
            for lane, idx in enumerate(positions):
                values["members"].append(dict(id=name, arm=arm, lane=lane, candidate=idx))
        for j, (p, trials) in enumerate(zip(case["builds"], group, strict=True)):
            values["panels"].append(
                dict(
                    id=name,
                    candidate=j,
                    build=asdict(game.Build(*p)),
                    installation=asdict(stress),
                    grade=game.grade(trials),
                    passed=sum(v["admissible"] for v in trials),
                )
            )
            values["measurements"].extend(measurements(name, j, trials))
    return {
        k: experience.table(schema, values[k])
        for k, schema in dict(panels=PANELS, members=MEMBERS, measurements=MEASUREMENTS).items()
    }


def combine(frames):
    keys = set(frames[0])
    if any(set(v) != keys for v in frames):
        raise ValueError("Panel schemas must match")
    return {k: pa.concat_tables([x[k] for x in frames]) for k in frames[0]}


def hardware(root, book, split):
    if split == "validation":
        plans = [panels.validation()]
    elif split == "test":
        plans = [panels.panel(stage, book) for stage in g.PANELS]
    else:
        raise ValueError("Unexpected hardware split")
    parts = []
    for spec in plans:
        stamp, records = panels.collect(root, spec)
        tables = panel_tables(spec, records)
        if len(tables["measurements"]) != stamp["launches"]:
            raise ValueError("Incomplete validation or held-out table")
        parts.append(tables)
    return combine(parts)


def answers(logs, spec, measurements_):
    rows = []
    for i, ((item, prompt, moves), case, data) in enumerate(
        zip(logs, spec["cases"], measurements_, strict=True)
    ):
        if i != item["index"] or list(moves) != live.settings()["policies"]:
            raise ValueError("Unknown actor or request")
        fault = item["diagnosis"]
        for arm, answer in moves.items():
            (idx,) = case["groups"][arm]
            if item["builds"][arm] != case["builds"][idx]:
                raise ValueError("Motor deployment changed")
            rows.append(
                dict(
                    id=trial_id("live", i),
                    observation=trial_id("readings", i),
                    arm=arm,
                    candidate=idx,
                    opening=asdict(game.Build(*item["opening"])),
                    installation=asdict(game.Installation(*case["installation"])),
                    prompt=prompt,
                    input_tokens=answer["tokens"],
                    diagnosis=fault,
                    code=item["codes"][arm],
                    correct_diagnosis=program.Edit.parse(item["codes"][arm]).fault == fault,
                    proposed=asdict(game.Build(*item["builds"][arm])),
                    probabilities=answer["probabilities"],
                    passed=sum(v["admissible"] for v in data[idx]),
                    grade=game.grade(data[idx]),
                )
            )
    return experience.table(EDITOR, rows)


def editors(root, sha):
    logs = []
    book = live.proposals(root, emit=lambda *x: logs.append(x))
    if digest(live.SEAL) != sha or play.read(live.SEAL) != book:
        raise ValueError("Unexpected committed answers")
    challenge = live.plan(book)
    start = live.readings()
    _, parents = panels.collect(root, start)
    _, trials = panels.collect(root, challenge)
    merged = combine([panel_tables(start, parents), panel_tables(challenge, trials)])
    merged["edits"] = answers(logs, challenge, trials)
    return merged


def assignments(root, book, *, pool=None, reserve=10, contacts=False):
    plan, measurements, info = reassign.collect(
        root, book, pool=pool, reserve=reserve, contacts=contacts
    )
    tables = panel_tables(plan, measurements)
    grid = reassignment.grid(*(tables[k].to_pylist() for k in reassignment.TABLES))
    report = dict(**info, results=reassignment.evaluate(*grid))
    primary = play.read(live.REPORT)
    if report["live"] != {k: primary["fine"][k] for k in report["live"]}:
        raise ValueError("Different physical evidence for Motor")
    compare_lock(primary["fine"]["arms"]["motor"]["score"], report["results"]["score"]["motor"])
    return tables, report


def all_tables(root, sha, edits):
    book = panels.locked(root / "panels", sha)
    compare_lock(play.read(panels.REPORT), panels.measure(root / "panels", sha))
    compare_lock(play.read(live.REPORT), live.measure(root / "editor", edits))
    for split in SPLITS:
        if split == "train":
            data = training(root)
        elif split == "editor":
            data = editors(root / "editor", edits)
        elif split == "assignment":
            data, report = assignments(root / "editor", play.read(live.SEAL))
            compare_lock(play.read(reassign.REPORT), report)
        else:
            data = hardware(root / "panels", book, split)
        yield from ((k, split, v) for k, v in data.items())
        yield "receipts", split, receipts(root, split)


def prepare(dest, root, sha, edits):
    if digest(panels.SEAL) != sha or digest(live.SEAL) != edits:
        raise ValueError("Supply both published deployment commitments")
    pkg = Package(dest, link_large=False)
    for name, path in inputs().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in all_tables(root, sha, edits):
        package.store(pkg, name, split, split, table)
        print(name, split, len(table), flush=True)
    pkg.finish(
        CARD, "AtomPile Motor League", "decisions", {k: turn_live.CAD[k] for k in joint.KEYS}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        selection=sha,
        edits=edits,
        protocol=g.PIN,
        package=digest(Path(__file__)),
        scripts=study.identity(
            [g, play, panels, live, constant_results, archive, package, reassign, reassignment]
        ),
        sources=sources(),
        card=digest(CARD),
        counts=dict(pkg.totals),
    )


def audit(folder, sha, dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Use an empty replay location")
    integrity.verify(folder, sha256=sha)
    if any(digest(folder / "provenance" / k) != v for k, v in sources().items()):
        raise ValueError("Different policies, settings or outcome")
    db = Snapshot(folder, sha256=sha)

    def table(name, split):
        return pa.Table.from_batches(list(db.batches(name, split)))

    for split in SPLITS:
        restore(dest, split, table("receipts", split))
    counts = defaultdict(dict)
    chosen = digest(panels.SEAL)
    edits = digest(live.SEAL)
    for k, split, expected in all_tables(dest, chosen, edits):
        if not package.equivalent(k, expected, table(k, split)):
            raise ValueError(f"Unexpected motor rows for {k}/{split}")
        counts[k][split] = len(expected)
        print("Verified", k, split, len(expected), flush=True)
    if dict(counts) != db.counts:
        raise ValueError("Different tables in portable evidence")
    return dict(
        dataset=sha,
        protocol=g.PIN,
        selection=chosen,
        edits=edits,
        counts=dict(counts),
        package=digest(Path(__file__)),
        reports=sources(),
    )
