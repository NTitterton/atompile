"""Compact lossless round trips for each complete H16 repair history."""

from __future__ import annotations

from collections import Counter

import pyarrow as pa

from atompile import elastic_search as seq
from atompile import regrow as m
from atompile import regrow_paths as tape

from . import body_archive as archive
from . import sector_archive as original
from .body_archive import FLOAT, INT, LONG, SITES, TEXT, encoded
from .elastic_points import R, report

LIGHT = pa.schema(
    dict(
        seed=LONG,
        policy=TEXT,
        id=INT,
        parent=INT,
        parent_carbons=SITES,
        minimum=INT,
        width=FLOAT,
        axial=FLOAT,
        target=INT,
        requested=SITES,
        new=SITES,
        carbon_sha256=TEXT,
        pair_mDa=LONG,
        result=TEXT,
        proxy=archive.PROXY,
    )
)
EXCHANGE = pa.struct(
    dict(
        remove=SITES,
        fill=SITES,
        carbon_sha256=TEXT,
        lost_A2=FLOAT,
        added_A2=FLOAT,
        delta_A2=FLOAT,
        result=TEXT,
        score_A2=FLOAT,
    )
)
TRADE = pa.schema(
    dict(
        seed=LONG,
        policy=TEXT,
        round=INT,
        parent_carbons=SITES,
        before=TEXT,
        initial_A2=FLOAT,
        available=LONG,
        charged=LONG,
        attempts=pa.list_(EXCHANGE),
        chosen=INT,
        after=TEXT,
        score_A2=FLOAT,
    )
)
POINT = pa.struct(dict(error=TEXT, score_A2=FLOAT))
PATHS = pa.schema(
    dict(
        start=TEXT,
        player=TEXT,
        turn=INT,
        body_carbons=SITES,
        carbon_sha256=TEXT,
        spring_A2=FLOAT,
        available=LONG,
        rejections_json=TEXT,
        options=pa.list_(original.EDIT),
        prompt=TEXT,
        letters=TEXT,
        question=TEXT,
        tester=INT,
        results=pa.list_(POINT),
        kept=TEXT,
        after=TEXT,
    )
)
SCORE = pa.struct(dict(player=TEXT, logits=pa.list_(pa.float32())))
QUERIES = pa.schema(dict(question=TEXT, prompt=TEXT, tokens=INT, scores=pa.list_(SCORE)))
RULES = pa.schema(dict(settings_json=TEXT, history_sha256=TEXT))
METHODS = {"thinning": ("once", "refresh"), "swaps": ("random", "local")}


def changes(mode, seed, policy, records, origin):
    if mode not in METHODS or policy not in METHODS[mode] or seed not in m.policies.ORIGINS:
        raise ValueError("Unexpected edit study")
    seed_ids = origin["removed_carbon_ids"]
    if archive.c.stamp(seed_ids) != origin["carbon_sha256"]:
        raise ValueError("Different starting shape")
    if mode == "thinning":
        indices = {-1: seed_ids}
        for q in records:
            parent = indices[q["parent"]]
            if q["result"] == "scored":
                indices[q["id"]] = seq.restored(parent, q["new"], [], q["carbon_sha256"])
            yield dict(seed=seed, policy=policy, parent_carbons=parent, **q)
    else:
        current = seed_ids
        for q in records:
            yield dict(seed=seed, policy=policy, parent_carbons=current, **q)
            if q["chosen"] is not None:
                choice = q["attempts"][q["chosen"]]
                current = seq.restored(current, choice["remove"], choice["fill"], q["after"])


def original_record(row):
    q = {
        k: v
        for k, v in row.items()
        if k not in ("seed", "policy", "parent_carbons") and v is not None
    }
    if "attempts" in q:
        q["chosen"] = row["chosen"]
        q["attempts"] = [{k: v for k, v in e.items() if v is not None} for e in q["attempts"]]
    return q


def evolution(mode):
    local = mode == "thinning"
    file = "lighter-paths" if local else "material-swaps"
    store = archive.compressed(R / (file + ".json.gz"), 30_000_000)
    origins = report("body-topology")["searches"]["updated"]
    history = report("lighter-gears" if local else "swap-choices")
    out = []
    for k in m.policies.ORIGINS:
        seed = str(k)
        start = origins[seed]["choice"]
        for policy in METHODS[mode]:
            records = store[seed][policy]
            items = list(changes(mode, k, policy, records, start))
            table = pa.Table.from_pylist(items, schema=LIGHT if local else TRADE)
            raw = table.to_pylist()
            if [original_record(q) for q in raw] != records:
                raise ValueError("Lossy edit history")
            output = history["selection"][seed][policy]
            if local:
                bodies = list(seq.thin(raw))
                if Counter(q["result"] for q in raw) != output["counts"]:
                    raise ValueError("Different screened count")
                for choice in output["choices"].values():
                    if choice is None:
                        continue
                    i = choice["proposal"]
                    if (bodies[i] if i != -1 else start["removed_carbon_ids"]) != choice[
                        "removed_carbon_ids"
                    ]:
                        raise ValueError("Different lightweight nomination")
            else:
                if list(seq.swapped(raw))[-1] != output["removed_carbon_ids"]:
                    raise ValueError("Different twist drawing")
            out.append(table)
    if set(store) != set(origins) or any(set(v) != set(METHODS[mode]) for v in store.values()):
        raise ValueError("Wrong source population")
    return pa.concat_tables(out)


def paths(log, plan):
    """One row per round, including the last round if no action is possible."""
    inputs = {}
    items = []
    for name, t in tape.sim.trials(plan).items():
        for step in log["paths"][name]:
            menu = step["menu"]
            obs = t.options(menu)
            decision = step["decision"]
            scores = decision or {}
            query = scores.get("question")
            prompt = m.game.prompt(obs) if obs is not None else None
            if query is not None and inputs.setdefault(query, prompt) != prompt:
                raise ValueError("Two prompts with the same key")
            body = t.body
            t.advance(menu, decision, step["results"])
            items.append(
                dict(
                    start=t.start,
                    player=t.policy,
                    turn=len(t.steps),
                    body_carbons=body["body_carbons"],
                    carbon_sha256=menu["carbon_sha256"],
                    spring_A2=menu["spring_A2"],
                    available=menu["available"],
                    rejections_json=encoded(menu["rejections"]),
                    options=menu["options"],
                    prompt=prompt,
                    letters=scores.get("letters"),
                    question=query,
                    tester=scores.get("tester"),
                    results=step["results"],
                    kept=step["kept"],
                    after=t.body["carbon_sha256"],
                )
            )
    queries = []
    for key in sorted(log["queries"]):
        data = log["queries"][key]
        queries.append(
            dict(
                question=key,
                prompt=inputs[key],
                tokens=data["tokens"],
                scores=[dict(player=k, logits=data["logits"][k]) for k in m.policies.PLAYERS],
            )
        )
    a = pa.Table.from_pylist(items, schema=PATHS)
    b = pa.Table.from_pylist(queries, schema=QUERIES)
    rebuilt, lineup = seq.recovered(a.to_pylist(), b.to_pylist(), plan)
    if tape.r.q.fingerprint(rebuilt) != tape.r.q.fingerprint(log):
        raise ValueError("Different trajectory after serialization")
    return a, b, lineup


def records():
    plan = report("regrow-start")
    log = tape.r.q.read(tape.r.PATHS)
    choices = report("regrow-choices")
    if tape.r.q.fingerprint(log) != choices["history"]:
        raise ValueError("Different search archive")
    steps, questions, lineup = paths(log, plan)
    summaries = {k + "." + p: t.summary() for (k, p), t in lineup.items()}
    if summaries != choices["paths"] or any(
        t.body != choices["finalists"][t.body["carbon_sha256"]]["body"] for t in lineup.values()
    ):
        raise ValueError("Changed search winner")
    yield "paths", "practice", steps
    yield "queries", "practice", questions
    yield (
        "rules",
        "regrow",
        pa.Table.from_pylist(
            [dict(settings_json=encoded(plan), history_sha256=choices["history"])], schema=RULES
        ),
    )
