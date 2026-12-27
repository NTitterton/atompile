"""Read a league trajectory without the model or any cached hidden vectors."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile.fetch import digest
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.rival import archive, game, league, policy, program

from . import contest, head, study

DECISION = pa.schema(
    {
        "id": pa.string(),
        "round": pa.int16(),
        "lane": pa.int8(),
        "parent": archive.BUILD,
        "installation": archive.STRESS,
        "prompt": pa.string(),
        "input_tokens": pa.int16(),
        "diagnosis": pa.int8(),
        "passed": pa.int8(),
        "grade": pa.float64(),
        "reward": pa.float64(),
        "choice": pa.int8(),
        "selected": archive.BUILD,
    }
)
DISTRIBUTION = pa.list_(pa.list_(pa.float32()))
RESPONSE = pa.schema(
    {
        "id": pa.string(),
        "candidate": pa.int8(),
        "code": pa.string(),
        "build": archive.BUILD,
        "correct_diagnosis": pa.bool_(),
        "probabilities": DISTRIBUTION,
        "passed": pa.int8(),
        "grade": pa.float64(),
        "reward": pa.float64(),
        "advantage": pa.float64(),
        "retained": pa.bool_(),
    }
)
SCHEMAS = dict(decisions=DECISION, replies=RESPONSE, offers=archive.OFFERS, launches=archive.LAUNCH)


def table(schema, rows):
    if not rows or any(set(row) != set(schema.names) for row in rows):
        raise ValueError("Missing or unknown trajectory fields")
    result = pa.Table.from_pylist(rows, schema=schema)
    if result.to_pylist() != rows:
        raise ValueError("Lossy physical or probability conversion")
    return result


def action_check(data, step):
    """Recover every field from the saved pre-update distribution and the study seed."""
    matrix = np.asarray(data["probabilities"], dtype=np.float64)
    masks = head.field_mask("cpu").numpy()
    n = contest.cfg()["children"] * contest.cfg()["lanes"]
    if (
        matrix.shape != (n, *masks.shape)
        or not np.isfinite(matrix).all()
        or (matrix < 0).any()
        or matrix[:, ~masks].any()
        or not np.allclose(matrix.sum(-1), 1, rtol=1e-6, atol=1e-7)
        or len(data["lengths"]) != n
        or any(
            type(v) is not int or not 1 <= v <= study.settings()["examples"]["length_limit"] - 5
            for v in data["lengths"]
        )
    ):
        raise ValueError("Invalid action distribution or repair prompt length")
    return contest.replay_choices(data, step)


def replay(root, step, chain, parents, tester, opt):
    folder = root / f"round-{step:03}"
    record = folder / "commit.json"
    sealed = json.loads(record.read_bytes())
    files = sealed["files"]
    if (
        sealed["previous"] != chain
        or set(files) != set(contest.FILES)
        or any(files[f] != digest(folder / f) for f in contest.FILES if f.endswith(".json.gz"))
    ):
        raise ValueError("Changed round or missing physical measurements")
    offers, stresses, ids, prob = contest.challenge(tester, parents, step)
    opening = contest.launches(folder / "opening.json.gz", chain, parents, stresses, None)
    prompts = [
        program.describe(b, s, z) for b, s, z in zip(parents, stresses, opening, strict=True)
    ]
    data = league.restore(folder / "proposal.json.gz")
    if (
        data["key"] != fingerprint(dict(previous=chain, step=step, inputs=prompts))
        or data["states"] != files["actions.safetensors"]
    ):
        raise ValueError("Changed online prompts or state commitment")
    actions = action_check(data, step)
    width = contest.cfg()["children"]
    children = [a.apply(parents[i // width]) for i, a in enumerate(actions)]
    replies = contest.launches(
        folder / "answers.json.gz",
        chain,
        children,
        [s for s in stresses for _ in range(width)],
        None,
    )
    pay, status, winners = contest.slot_rewards(opening, children, replies)
    retained = contest.promote(parents, children, winners)
    diagnoses = [program.diagnosis(v) for v in opening]
    training = policy.learn_tester(ids, prob, pay, tester, opt)
    totals = contest.outcomes(
        opening, replies, parents, children, stresses, actions, diagnoses, winners
    )
    compare_lock(
        sealed["round"],
        dict(
            step=step,
            selected=offers,
            parents=[v.program for v in parents],
            open_rewards=status,
            diagnoses=diagnoses,
            candidates=[v.program for v in children],
            rewards=pay.tolist(),
            winners=winners,
            retained=[v.program for v in retained],
            tester=training,
            results=totals,
        ),
    )
    context = dict(
        round=sealed["round"],
        messages=prompts,
        sampled=data,
        parents=parents,
        stresses=stresses,
        opening=opening,
        children=children,
        replies=replies,
        advantage=policy.advantages(pay).tolist(),
    )
    sha = digest(record)
    brief = dict(
        index=step,
        seal=sha,
        designer=sealed["designer"],
        tester=sealed["round"]["tester"],
        outcomes=totals,
    )
    return retained, sha, brief, files["adapter.safetensors"], context


def tables(context):
    proof = context["round"]
    cfg = contest.cfg()
    step, width = proof["step"], cfg["children"]
    sampled = context["sampled"]
    selected = proof["selected"]
    decisions, replies, offers, launches = [], [], [], []
    for i, b in enumerate(context["parents"]):
        name = f"league.{step:03}.{i:02}"
        s = context["stresses"][i]
        group = context["opening"][i]
        opening = game.report(group)
        first = i * width
        if len(set(sampled["lengths"][first : first + width])) != 1:
            raise ValueError("Children must see the same prompt")
        decisions.append(
            dict(
                id=name,
                round=step,
                lane=i,
                parent=asdict(b),
                installation=asdict(s),
                prompt=context["messages"][i],
                input_tokens=sampled["lengths"][first],
                diagnosis=proof["diagnoses"][i],
                passed=opening["passed"],
                grade=opening["grade"],
                reward=opening["training"],
                choice=proof["winners"][i],
                selected=asdict(game.Build(*proof["retained"][i])),
            )
        )
        launches.extend(archive.launches(name, 0, b, s, group, cfg))
        proposed = game.draw(cfg["seed"], 0, step, i, count=cfg["offers"])
        for j, offered in enumerate(proposed):
            offers.append(
                dict(
                    id=name,
                    offer=j,
                    installation=asdict(offered),
                    probability=selected["probabilities"][i][j],
                    selected=selected["sampled"][i] == j,
                )
            )
        for j in range(width):
            q = first + j
            new = context["children"][q]
            measured = context["replies"][q]
            report = game.report(measured)
            code = sampled["codes"][q]
            replies.append(
                dict(
                    id=name,
                    candidate=j + 1,
                    code=code,
                    build=asdict(new),
                    correct_diagnosis=program.Edit.parse(code).fault == proof["diagnoses"][i],
                    probabilities=sampled["probabilities"][q],
                    passed=report["passed"],
                    grade=report["grade"],
                    reward=report["training"],
                    advantage=context["advantage"][i][j],
                    retained=proof["winners"][i] == j + 1,
                )
            )
            launches.extend(archive.launches(name, j + 1, new, s, measured, cfg))
    return {
        k: table(schema, rows)
        for (k, schema), rows in zip(
            SCHEMAS.items(), (decisions, replies, offers, launches), strict=True
        )
    }


def trajectory(root, origin):
    path = root / "origin.json"
    recipe = json.loads(path.read_bytes())
    league.consistent(recipe["game"])
    if (
        recipe["run"] != study.PIN
        or recipe["procedure"] != digest(Path(contest.__file__))
        or recipe["initial"] != origin["sft"]
        or digest(root / "league.json") != origin["updates"]
    ):
        raise ValueError("Different initial repair adapter or study")
    chain = digest(path)
    tester, opt, parents = contest.begin()
    records = []
    final = None
    for step in range(contest.cfg()["rounds"]):
        parents, chain, note, final, context = replay(root, step, chain, parents, tester, opt)
        records.append(note)
        yield step, tables(context)
    if final != origin["league"]:
        raise ValueError("Different final repair model")
    n = sum(v["outcomes"][s]["launches"] for v in records for s in ("parent", "repairs"))
    compare_lock(
        json.loads((root / "league.json").read_bytes()),
        dict(
            recipe=digest(path),
            rounds=records,
            launches=n,
            final=[b.program for b in parents],
            adapter=final,
            protocol=study.PIN,
        ),
    )
