"""Reconstruct the nine constrained submission tables and their original grades."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from atombench import files
from atompile import direct_events as policy
from atompile import direct_grades as grades
from atompile import direct_players as archive
from atompile import event_results as api
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live

from . import event_archive as prompts

NAME = api.NAME
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/event-results.md")
RECEIPT = Path("reports/event-results-dataset.json")
PROOF = Path("reports/event-results-audit.json")
RUNNER = Path("examples/benchmark/grade_direct.py")
MODULES = (*prompts.MODULES, prompts, api, policy, grades, archive)
INTS = {"position", "unit", "case_index", "view", "gained", "lost", "seed", "prompts", "units"}
BOOLS = {"win", "ensemble", "higher_is_better"}


def dtype(key):
    if key in INTS:
        return pa.int32()
    if key in BOOLS:
        return pa.bool_()
    if key == "value":
        return pa.float64()
    return pa.string()


SCHEMAS = {
    k: pa.schema([(x, dtype(x)) for x in names])
    for k, names in (("answers", api.ANSWER), ("scores", api.SCORE))
}


def sources():
    data = dict(prompts.sources())
    data["rules-direct-events.json"] = policy.CONFIG
    data["direct-events.json"] = grades.SCORE
    data["direct-prompts.json"] = policy.TOKENS
    for key in policy.MODELS:
        summary, _ = archive.names(key)
        data[summary.name] = summary
    return data


def details():
    raw = [archive.names(k)[1] for k in policy.MODELS]
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(p) for k, p in sources().items()},
        scripts={m.__name__: digest(Path(m.__file__)) for m in MODULES},
        raw={p.name: digest(p) for p in raw},
    )


def entry():
    events = prompts.entry()
    pins = runpy.run_path(str(RUNNER))["PINS"]
    if set(pins) != set(policy.MODELS):
        raise ValueError("Need both published response records")
    source = json.loads(grades.SCORE.read_bytes())
    if files.encode(grades.score(events, pins)) != files.encode(source):
        raise ValueError("Stored event grades differ from independent regrade")
    saved = {k: archive.open_record(k, pins[k]) for k in policy.MODELS}
    return events, saved, source


def selected(split, reply, panel):
    if panel is None:
        if split in (*api.DESIGN, "inspect_test"):
            raise ValueError("Missing launch panel")
        return {}
    before, after = panel
    if len(after) != 48:
        raise ValueError("Incomplete edit menu")
    if split in api.DESIGN:
        return dict(before=f"{before:032x}", after=f"{after[reply['move']]:032x}")
    if split != "inspect_test":
        raise ValueError("Unexpected launch panel")
    caught = sum(
        1 << i
        for i, (start, mask) in enumerate(zip(reply["checks"], after, strict=True))
        if not (mask >> start) & 1
    )
    return dict(before=f"{before:032x}", caught_mask=f"{caught:012x}")


def tables(split, questions, replies, scorecard, panel=None):
    spec = api.questions.definition(split)
    order = api.players(split)
    if (
        len(questions) != spec.count
        or api.questions.files.digest(api.questions.transfer.lines(questions)) != spec.sha256
        or set(replies) != set(order)
        or set(scorecard) != set(order)
        or panel is not None
        and len(panel) != spec.count
    ):
        raise ValueError("Unexpected prompts, responses or grade inventory")
    answer_rows = []
    scores = []
    hashes = [files.digest(q["prompt"].encode()) for q in questions]
    for player in order:
        card = scorecard[player]
        summary = api.score(split, player, files.encode(card["grade"]).decode(), card["sha256"])
        scores.append(summary)
        rows = []
        for i, (q, text) in enumerate(
            zip(questions, replies[player].decode().splitlines(), strict=True)
        ):
            evidence = selected(split, api.unpack(text), None if panel is None else panel[i])
            rows.append(api.answer(split, player, i, q["id"], hashes[i], text, **evidence))
        api.validate(split, player, summary, rows)
        if api.packet(rows) != replies[player]:
            raise ValueError("Different line endings or response bytes")
        answer_rows.extend(rows)
    return {
        k: pa.Table.from_pylist(items, schema=SCHEMAS[k])
        for k, items in (("answers", answer_rows), ("scores", scores))
    }


def materialize(inputs):
    events, saved, source = inputs
    inspection = None
    for split, spec in api.questions.EVENTS.items():
        _, lib, rows, _ = events["packet"](spec.event)
        replies = grades.series(split, rows, saved)
        scorecard = source["events"][spec.event]["players"]
        panel = None
        if split == "preserve":
            starts = lib["observations"]()
            panel = [(v[2], a) for v, a in zip(starts, lib["answer_key"](starts), strict=True)]
        elif split in ("inspect_design", "inspect_test"):
            if inspection is None:
                cases = lib["inputs"]()
                inspection = [(v[1], a) for v, a in zip(cases, lib["answers"](cases), strict=True)]
            panel = inspection
        yield split, tables(split, rows, replies, scorecard, panel)


def prepare(dest):
    inputs = entry()
    pkg = Package(dest, link_large=False)
    for k, p in sources().items():
        pkg.add(p, "provenance/" + k)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        for split, result in materialize(inputs):
            for k, table in result.items():
                target = Path(scratch) / (k + "-" + split + ".parquet")
                pq.write_table(
                    table,
                    target,
                    compression="zstd",
                    compression_level=6,
                    row_group_size=api.questions.EVENTS[split].count if k == "answers" else 14,
                )
                pkg.table(k, split, target, rows=table.num_rows)
    if pkg.totals != api.COUNTS:
        raise ValueError("Unexpected answer or grade count")
    pkg.finish(
        CARD, "AtomBench Event Results", "scores", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    receipt = integrity.verify(dest, sha256=digest(dest / "manifest.json"))
    return dict(**receipt, counts=api.COUNTS, card=digest(CARD), **details())


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(p) for k, p in sources().items()):
            raise ValueError("Changed response or credit evidence")
    db = api.evidence(folder, sha256=sha)
    inputs = entry()
    for split, result in materialize(inputs):
        for k, table in result.items():
            got = pa.Table.from_batches(list(db.batches(k, split)))
            if got.schema != SCHEMAS[k] or not table.equals(got):
                raise ValueError("Changed result table")
    proof = api.replay(db)
    if proof["primary"] != inputs[2]["primary"]:
        raise ValueError("Changed comparison after reloading")
    return dict(dataset=sha, counts=db.counts, **details(), **proof)
