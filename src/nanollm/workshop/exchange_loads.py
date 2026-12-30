"""Construct one portable Open Exchange game and matched endpoint series per parent."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from atompile import exchange_loads as db
from atompile.fetch import digest

from . import exchange_archive as games
from . import flexible_exchange as trial
from . import response_points as p

a = db.game
TEXT, INT, LONG = p.TEXT, p.INT, p.LONG
PREFIX = pa.struct(dict(step=TEXT, state_sha256=TEXT, data=pa.binary()))
EDITS = pa.schema(
    dict(
        id=TEXT,
        move=INT,
        trial=TEXT,
        remove=pa.list_(LONG),
        fill=pa.list_(LONG),
        spring_ppm=pa.list_(LONG, 16),
        prefix_sha256=pa.list_(TEXT),
        partial=pa.list_(PREFIX),
    )
)
NOMINATIONS = pa.schema(
    dict(
        id=TEXT,
        method=TEXT,
        move=INT,
        trial=TEXT,
        nominations=pa.list_(INT),
        votes=INT,
        summed_logits=pa.list_(pa.float64()),
    )
)
RULES = pa.schema(
    dict(
        limits_json=TEXT, fixture_json=TEXT, target_ppm=INT, max_A=pa.float64(), max_eV=pa.float64()
    )
)
FOLDER = Path("flexible-exchange") / "measure"


def context():
    header = p.read(trial.PLAN)
    selected = trial.read(trial.SELECT, header["selection"])
    result = p.read(trial.REPORT)
    if (
        result["inputs"]["plan"] != digest(trial.PLAN)
        or result["selection"] != header["selection"]
        or result["choices"] != header["choices"]
        or result["spring"] != digest(games.j.REPORTS["test"])
        or result["raw"] != digest(trial.RAW)
        or result["inputs"]["protocol"] != trial.PIN
    ):
        raise ValueError("Changed measurement record")
    note, raw, cases, _ = games.players.locked(header["choices"])
    chosen = trial.candidates(selected, cases, note, raw)
    if (
        chosen != header["submitted"]
        or header["rules"] != trial.PIN
        or header["source"] != trial.source()
    ):
        raise ValueError("Unmatched placements or model answers")
    source = p.compressed(trial.RAW, 12_000_000)
    if len(source) != header["distinct"] or set(source) != set(result["drawings"]):
        raise ValueError("Unexpected trial inventory")
    return selected, chosen, result, source, note, raw, cases


def tables(ctx):
    selected, chosen, result, _, note, raw, cases = ctx
    positions = [row["index"] for row in selected["parents"]]
    draws = [games.game(*cases[i], "test") for i in positions]
    answers = games.decisions([r for _, r in cases], note, raw).take(positions)
    weights = note["linear"]
    _, local, data, _ = db.menus.recover(draws, answers.to_pylist(), weights)
    nominations = []
    for i, (r, picks) in enumerate(zip(draws, chosen, strict=True)):
        actual = a.choose(db.menus.inventory(r), i, local, data)
        if actual != {k: picks[k] for k in ("moves", "votes")} or r["id"] != picks["id"]:
            raise ValueError("Different answer or vote")
        for k in a.METHODS:
            j = picks["moves"][k]
            vote = picks["votes"].get(k)
            nominations.append(
                dict(
                    id=r["id"],
                    method=k,
                    move=j,
                    trial=f"{i}-{j:04d}",
                    nominations=vote["nominations"] if vote else [j],
                    votes=vote["votes"] if vote else 1,
                    summed_logits=vote["summed_logits"] if vote else None,
                )
            )
    limits = result["inputs"]["limits"]
    cfg = dict(
        limits_json=p.encoded(limits),
        fixture_json=p.encoded(selected["fixture"]),
        target_ppm=a.flex.TARGET,
        max_A=a.returns.THRESHOLDS[1],
        max_eV=a.returns.ENERGY,
    )
    yield "rotors", "geometry", games.sa.archive.rotors().slice(0, 3)
    yield "games", "test", pa.Table.from_pylist(draws, schema=games.GAMES)
    yield "decisions", "test", answers
    yield "coefficients", "train", pa.Table.from_pylist([weights], schema=games.COEFFICIENTS)
    yield "rules", "settings", pa.Table.from_pylist([cfg], schema=RULES)
    yield "nominations", "test", pa.Table.from_pylist(nominations, schema=NOMINATIONS)


def parents(selected):
    expected = {v["id"] + ".parent": v for v in selected["parents"]}
    options = {x.trial["id"]: x for x in p.unloading(db.STUDY) if x.trial["id"] in expected}
    for uid, v in expected.items():
        run = options[uid]
        t = run.trial
        if (
            t["arcs"] != v["arcs"]
            or t["pair_mDa"] != v["pair_mDa"]
            or t["carbon_sha256"] != v["parent"]
            or t["saved"] != 17
        ):
            raise ValueError("Changed anchor measurement")
        yield run


def prefix(base, stop, arcs, sites, folder):
    steps = ["zero", *(f"{s}.{load}" for s in arcs for load in a.flex.LOADS[1:])]
    if len(stop) >= len(steps) or sorted(stop) != sorted(k + ".bin" for k in steps[: len(stop)]):
        raise ValueError("Expected a stopped prefix")
    hashes = []
    saved = []
    for step in steps[: len(stop)]:
        name = step + ".bin"
        sha = stop[name]
        hashes.append(sha)
        if base is not None:
            path = base / folder / "loads" / name
            if path.resolve() != path or path.stat().st_size != 48 * sites:
                raise ValueError("Invalid partial trajectory")
            data = path.read_bytes()
            db.rim.e.gear_states.array(sites, data, sha)
            saved.append(dict(step=step, state_sha256=sha, data=data))
    return hashes, saved


def child(base, origin, index, arcs, move, change, expected, entry):
    key = f"{index}-{move:04d}"
    folder = FOLDER / key
    info = entry["measurement"]
    sites = sum(origin["counts"][:2])
    if (
        info["tag"] != key
        or info["id"] != origin["id"]
        or info["pair_mDa"] != origin["pair_mDa"]
        or info["move"] != move
        or change["move"] != move
        or info["carbon_sha256"] != change["carbon_sha256"]
        or entry["spring"] != expected["spring"]
    ):
        raise ValueError("Changed intervention")
    ids = sorted((set(origin["body_carbons"]) - set(change["fill"])) | set(change["remove"]))
    body = dict(body_carbons=ids, carbon_sha256=info["carbon_sha256"], pair_mDa=info["pair_mDa"])
    values, files, stops = {}, {}, {}
    stopped = info["failure"]
    if stopped is not None:
        if info["measurement"] is not None or info["releases"] is not None:
            raise ValueError("Inconsistent stopped run")
        hashes, saved = prefix(base, info["partial"], arcs, sites, folder)
        wanted = None
    else:
        hashes, saved = [], []
        zero, points = a.returns.access(info, db.STUDY)
        if set(points) != set(info["releases"]):
            raise ValueError("Unexpected release schedule")
        values["zero"] = (zero, None)
        files["zero"] = folder / "loads" / "zero.bin"
        for tag, row in points.items():
            values[tag] = (row, None)
            files[tag] = folder / "loads" / (tag + ".bin")
            release = info["releases"][tag]
            name = tag + ".off"
            if release["failure"] is None:
                values[name] = (release["record"], release["audit"])
                files[name] = folder / "returns" / (tag + ".bin")
            else:
                stops[name] = release["failure"]
        wanted = expected["releases"]
    metadata = dict(parent=origin["id"], move=move, checks=info["audit"])
    trial_run = p.build(
        db.STUDY,
        key,
        arcs,
        body,
        sites,
        metadata,
        values,
        files,
        wanted,
        failure=stopped,
        stops=stops,
    )
    return trial_run, dict(
        id=origin["id"],
        move=move,
        trial=key,
        remove=change["remove"],
        fill=change["fill"],
        spring_ppm=entry["spring"],
        prefix_sha256=hashes,
        partial=saved,
    )


def series(ctx, root=None):
    selected, chosen, result, source, _, _, cases = ctx
    runs = list(parents(selected))
    edits = []
    for i, (row, group) in enumerate(zip(selected["parents"], chosen, strict=True)):
        for key in sorted(group["changes"], key=int):
            move = int(key)
            k = f"{i}-{move:04d}"
            new, record = child(
                root,
                cases[row["index"]][0],
                i,
                row["arcs"],
                move,
                group["changes"][key],
                result["drawings"][k],
                source[k],
            )
            runs.append(new)
            edits.append(record)
    if len(edits) != len(source):
        raise ValueError("Missing child")
    offset = 0
    for run in runs:
        run.trial["offset"] = offset
        offset += run.trial["saved"]
    return runs, edits
