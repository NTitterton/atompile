"""Assemble Machine Practice after publication of both model comparison reports."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from atompile import inkling_practice as ink
from atompile import integrity
from atompile import practice as s
from atompile import practice_compare as compare
from atompile import practice_scores as packet
from atompile import practice_tables as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live

NAME = api.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/machine-practice.md")
RECEIPT = Path("reports/machine-practice-dataset.json")
PROOF = Path("reports/machine-practice-audit.json")
TEXT, FLAG, FLOAT, INT = pa.string(), pa.bool_(), pa.float64(), pa.int32()
SCHEMAS = {
    "questions": pa.schema(dict(id=TEXT, event=TEXT, view=TEXT, prompt=TEXT)),
    "answers": pa.schema(
        dict(id=TEXT, event=TEXT, original=pa.list_(TEXT), rotated=pa.list_(TEXT), item_json=TEXT)
    ),
    "options": pa.schema(
        dict(
            id=TEXT,
            event=TEXT,
            original=TEXT,
            rotated=TEXT,
            action_json=TEXT,
            optimal=FLAG,
            is_none=FLAG,
            qualified=FLAG,
            mass_Da=FLOAT,
            diameter_A=FLOAT,
            within_budget=FLAG,
            cycle=TEXT,
            floor_pN_nm=FLOAT,
            minimum_power_nW=FLOAT,
            peak_input_eV=FLOAT,
            starts=INT,
            passing=INT,
            passed=pa.list_(pa.int8()),
            installed=INT,
        )
    ),
    "decisions": pa.schema(
        dict(
            player=TEXT,
            view=TEXT,
            id=TEXT,
            event=TEXT,
            answer=TEXT,
            original_letter=TEXT,
            probability=FLOAT,
            logits=pa.list_(pa.float32(), 6),
        )
    ),
}


def sources():
    return {
        path.name: path
        for path in (
            packet.INPUTS,
            packet.REPORT,
            packet.REPLAY,
            ink.RECORD,
            ink.REPEAT,
            compare.ANSWERS,
            compare.RESULT,
            ink.RESULT,
            Path("configs/machine-practice.json"),
            Path("sources/catalog.json"),
            Path("sources/objects.csv"),
            Path("third_party/Diamond_Machine_Parts.LICENSE"),
        )
    } | {"inkling-settings.json": ink.CONFIG}


def details():
    return dict(
        sources={k: digest(path) for k, path in sources().items()},
        scripts={
            m.__name__: digest(Path(m.__file__)) for m in (s, packet, compare, ink, api, api.pairs)
        },
        package=digest(Path(__file__)),
        questions=s.RECEIPT,
        key=digest(compare.KEY),
        predictions=digest(packet.RAW),
        roster=list(api.PLAYERS),
    )


def submissions():
    """No simulation outcomes are needed for either question order."""
    pins = api.pairs.INPUTS
    note, raw = packet.load(pins["gpt"])
    packet.verify_replay(note, pins["gpt"], pins["proof"])
    first = ink.read(ink.RECORD, pins["inkling"])
    second = ink.read(ink.REPEAT, pins["repeat"])
    if not ink.compare(first, second)["identical"]:
        raise ValueError("Different repeated submissions")
    return packet.questions(), dict(raw["scores"], inkling=[q["logits"] for q in first["records"]])


def blind(rows, players):
    if set(players) != set(api.PLAYERS):
        raise ValueError("Unexpected players")
    if len(rows) != packet.N or any(len(players[name]) != len(rows) for name in players):
        raise ValueError("Expected a prediction for each prompt")
    for view in s.ORDERS:
        indices = [i for i, r in enumerate(rows) if r["view"] == view]
        questions = [rows[i] for i in indices]
        if packet.sha(api.jsonl(questions)) != api.QUESTIONS[view]:
            raise ValueError("Different questions")
        yield "questions", view, "prompts", questions
        for j, name in enumerate(api.PLAYERS):
            yield (
                "decisions",
                view,
                f"player-{j:02}",
                [
                    api.decision(name, view, rows[i]["event"], rows[i]["id"], players[name][i])
                    for i in indices
                ],
            )


def labeled(items):
    if [(q["event"], q["id"]) for q in items] != list(api.ids("original")):
        raise ValueError("Different order of answer IDs")
    yield "answers", "practice", "key", [api.answer(q) for q in items]
    yield "options", "practice", "choices", [api.option(q, j) for q in items for j in range(6)]


def write(pkg, parts):
    with TemporaryDirectory(dir=pkg.path.parent) as temp:
        for name, split, part, rows in parts:
            path = Path(temp) / (part + ".parquet")
            table = pa.Table.from_pylist(rows, schema=SCHEMAS[name])
            if table.to_pylist() != rows:
                raise ValueError("Lossy practice conversion")
            pq.write_table(table, path, compression="zstd", compression_level=6)
            pkg.table(name, split, path, rows=len(rows))
            path.unlink()


def outcomes():
    pins = api.pairs.INPUTS
    answers = digest(compare.ANSWERS)
    proof = s.parse(compare.ANSWERS.read_bytes())
    items = s.load(compare.KEY, proof["key_sha256"])
    gpt = s.parse(compare.RESULT.read_bytes())
    extra = s.parse(ink.RESULT.read_bytes())
    if (
        gpt["record"] != pins["gpt"]
        or gpt["replay"] != pins["proof"]
        or extra["record"] != pins["inkling"]
        or extra["replay"] != pins["repeat"]
        or any(doc["answers"] != answers or doc["packet"] != s.RECEIPT for doc in (gpt, extra))
        or proof["scorer"] != digest(Path(s.__file__))
        or proof["packet"] != s.RECEIPT
    ):
        raise ValueError("Incomplete or different grading record")
    return items, gpt, extra


def prepare(dest):
    items, _, _ = outcomes()
    pkg = Package(dest, link_large=False)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    write(pkg, blind(*submissions()))
    write(pkg, labeled(items))
    if pkg.totals != api.COUNTS:
        raise ValueError("Different practice counts")
    pkg.finish(
        CARD, "AtomPile Machine Practice", "questions", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=api.COUNTS,
        card=digest(CARD),
        **details(),
    )


def check_blind(db):
    rows, scores = submissions()
    count = vectors = 0
    for name, view, _, expected in blind(rows, scores):
        if name == "questions":
            observed = api.questions(db, view)
            count += len(observed)
        else:
            observed = api.predictions(db, expected[0]["player"], view)
            vectors += len(observed)
        if packet.encode(observed) != packet.encode(expected):
            raise ValueError("Changed public prompts or scores")
    return dict(prompts=count, players=len(scores), decisions=vectors, logits=6 * vectors)


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        for name, path in sources().items():
            if digest(path) != digest(folder / "provenance" / name):
                raise ValueError("Source receipt changed")
    items, gpt, extra = outcomes()
    db = api.evidence(folder, sha256=sha)
    totals = check_blind(db)
    actual = api.key(db)
    if (
        actual != items
        or packet.encode(dict(version=s.VERSION, receipt=s.RECEIPT, items=actual)) + b"\n"
        != compare.KEY.read_bytes()
    ):
        raise ValueError("Scoring key changed")
    for name, view, _, expected in labeled(actual):
        if packet.encode(list(api.records(db, name, view))) != packet.encode(expected):
            raise ValueError("Different option or answer data")
    groups = {}
    summaries = {}
    for player in api.PLAYERS:
        replies = {view: api.replies(db, player, view).splitlines() for view in s.ORDERS}
        grade = s.evaluate(actual, *replies.values())
        if any(grade["issues"].values()):
            raise ValueError("Invalid decision file")
        if player in packet.POLICIES and grade != gpt["scores"][player]:
            raise ValueError("Different primary score")
        if player in ("base", "inkling"):
            responses = {
                view: s.submission(data, actual, view)[0] for view, data in replies.items()
            }
            groups[player] = responses
            if (
                compare.collect(actual, [responses])
                != extra["inkling" if player == "inkling" else "gpt_oss"]
            ):
                raise ValueError("Different comparison score")
        summaries[player] = grade
    if compare.changes(actual, [groups["base"]], [groups["inkling"]]) != extra["inkling_minus_gpt"]:
        raise ValueError("Different paired contrast")
    return dict(
        dataset=sha,
        counts=db.counts,
        **details(),
        **totals,
        options=6 * len(actual),
        summary_sha256=packet.sha(packet.encode(summaries)),
    )
