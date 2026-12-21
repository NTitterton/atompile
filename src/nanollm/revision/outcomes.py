"""Pair five-call editing strategies, then challenge their chosen mounts over full cycles."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears import transfer
from nanollm.gears.parts import REFERENCE
from nanollm.posttrain.moving_arena import MovingBrief
from nanollm.synthesis.outcomes import paired, resample

from .episode import history_score, trace
from .questions import QUESTIONS, ROOT, VERSION, cell, read, settings

TRANSFER = Path("configs/transfer.json")
CYCLES = Path("runs/revision-cycles")
TEST = ROOT / "test"


def judge(ex, choices):
    """Recover short utility at every call, using a fresh simulator lookup."""
    b = MovingBrief(**json.loads(ex.details))
    game = b.payoffs()
    screen = trace(ex, list(ex.actions))
    history_score(game, screen)
    if ex.answer != game.teacher or screen["best"] != game.actions[int(game.robust.argmax())]:
        raise ValueError("Changed nominal target or full-menu tie breaking")
    lookup = {a["code"]: a for a in screen["attempts"]}
    outcomes = {}
    for name, codes in choices.items():
        n = 1 if name == "opening" else 75 if name == "screen" else 5
        if (
            len(codes) != n
            or len(set(codes)) != n
            or not set(codes) <= set(ex.actions)
            or name == "screen"
            and tuple(codes) != ex.actions
            or name not in ("screen", "editor")
            and codes[0] != choices["opening"][0]
        ):
            raise ValueError("Invalid action budget, opening or ranking")
        attempts = [lookup[c] for c in codes]
        leaders = [max(attempts[: i + 1], key=lambda row: row["robust"]) for i in range(n)]
        best = leaders[-1]
        i = game.actions.index(best["code"])
        outcomes[name] = dict(
            actions=list(codes),
            move=best["code"],
            calls=n,
            short_utility=best["robust"],
            short_all_pass=best["passed"] == 36,
            short_nominal_pass=bool(game.feasible[i, game.center]),
            first_pass=next((i for i, a in enumerate(attempts, 1) if a["passed"] == 36), None),
            best=[v["robust"] for v in leaders],
            returned=[v["passed"] == 36 for v in leaders],
            passed=[v["passed"] for v in attempts],
        )
    return outcomes


def by_policy(records):
    return dict(
        requests=len(records),
        calls=records[0]["calls"],
        mean_best=np.mean([r["best"] for r in records], axis=0).tolist(),
        first_passes=[
            sum(row["first_pass"] == k for row in records)
            for k in range(1, records[0]["calls"] + 1)
        ],
        returned=np.sum([r["returned"] for r in records], axis=0).tolist(),
        mean_utility=float(np.mean([r["short_utility"] for r in records])),
        nominal=sum(r["short_nominal_pass"] for r in records),
        feasible=sum(r["short_all_pass"] for r in records),
    )


def contrast(left, right, draws):
    def differences(key):
        return paired([a[key] for a in left], [b[key] for b in right], draws)

    pairs = list(zip(left, right, strict=True))
    return dict(
        utility=differences("short_utility"),
        feasible=differences("short_all_pass"),
        nominal=differences("short_nominal_pass"),
        changed_attempts=sum(a["actions"] != b["actions"] for a, b in pairs),
        changed_sets=sum(set(a["actions"]) != set(b["actions"]) for a, b in pairs),
        changed_final=sum(a["move"] != b["move"] for a, b in pairs),
        better=sum(a["short_utility"] > b["short_utility"] for a, b in pairs),
        worse=sum(a["short_utility"] < b["short_utility"] for a, b in pairs),
        gained=sum(a["short_all_pass"] and not b["short_all_pass"] for a, b in pairs),
        lost=sum(b["short_all_pass"] and not a["short_all_pass"] for a, b in pairs),
    )


def summarize(cfg, rows, proposals, recommended):
    policies = cfg["test"]["policies"]
    if (
        recommended not in ("supervised", "self_play")
        or set(proposals) != set(policies)
        or len({r.id for r in rows}) != len(rows)
        or any(len(v) != len(rows) for v in proposals.values())
        or any(r.task != "drive" or r.split != "test" for r in rows)
    ):
        raise ValueError("Wrong revision policies or panel")
    records = [judge(ex, {k: proposals[k][i] for k in policies}) for i, ex in enumerate(rows)]
    table = {key: [r[key] for r in records] for key in policies}
    table["recommended"] = table[recommended]
    groups = ["/".join(map(str, cell(MovingBrief(**json.loads(ex.details))))) for ex in rows]
    draws = resample(groups, label=VERSION, draws=cfg["test"]["bootstrap_draws"])
    summary = dict(
        requests=len(rows),
        strata=len(set(groups)),
        recommended=recommended,
        policies={k: by_policy(table[k]) for k in policies},
        meshes={
            mesh: {
                k: by_policy([v for r, v in zip(rows, table[k], strict=True) if r.object == mesh])
                for k in policies
            }
            for mesh in sorted({e.object for e in rows})
        },
        contrasts={
            f"{a}_vs_{b}": contrast(table[a], table[b], draws) for a, b in cfg["test"]["contrasts"]
        },
    )
    return summary, [dict(id=r.id, results=v) for r, v in zip(rows, records, strict=True)]


def cycle_config(cfg):
    result = read(TRANSFER)
    spec = cfg["test"]
    if (
        result["per_cell"] != spec["full_per_cell"]
        or result["version"] != transfer.VERSION
        or result["bootstrap"]["draws"] != spec["bootstrap_draws"]
    ):
        raise ValueError("Different complete-cycle protocol")
    result.update(
        primary="Mean admissible delivery with failures scored zero, recommended minus ranking",
        policies=[*spec["policies"], "recommended"],
        contrasts=spec["contrasts"],
    )
    return result


def cycle_plan(rows, scored, report):
    cfg = cycle_config(settings())
    lock = report["selection"]
    source = QUESTIONS / "test.parquet"
    earlier = read(QUESTIONS / "test.json")
    selected = list(transfer.select(rows, cfg["per_cell"]))
    if (
        earlier["cycles"] != [dict(id=ex.id, order=i) for i, ex in selected]
        or earlier["sha256"] != digest(source)
        or earlier["lock"] != digest(ROOT / "locked.json")
        or lock != read(ROOT / "locked.json")
        or report["scored"] != digest(TEST / "scored.json")
    ):
        raise ValueError("Full-cycle subset or decision changed")
    lookup = {r["id"]: r["results"] for r in scored}
    requests = []
    for slot, row in selected:
        entry = lookup[row.id]
        moves = {
            key: entry[lock["recommended"] if key == "recommended" else key]
            for key in cfg["policies"]
        }
        actions = {k: v["actions"] for k, v in moves.items()}
        fields = ("move", "calls", "short_utility", "short_nominal_pass", "short_all_pass")
        actions_by_policy = {k: {f: m[f] for f in fields} for k, m in moves.items()}
        b = MovingBrief(**json.loads(row.details))
        requests.append(
            dict(
                id=row.id, slot=slot, brief=asdict(b), sequences=actions, selected=actions_by_policy
            )
        )
    return dict(
        config=cfg,
        requests=requests,
        selection=lock,
        revision=digest(TEST / "result.json"),
        test=digest(TEST / "scored.json"),
        briefs=digest(source),
        cad=digest(REFERENCE),
        code=transfer.source_hashes(),
    )
