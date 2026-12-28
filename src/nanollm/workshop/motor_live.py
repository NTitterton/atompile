"""One motor repair, with every direct response committed before fine integration."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, program

from . import assess, cache, generate, study
from . import motor_game as g
from . import motor_panels as panels
from . import motor_play as play

ROOT = g.ROOT / "editor"
SEAL = Path("reports/motor-edits.json")
REPORT = Path("reports/motor-repairs.json")


def settings():
    cfg = g.settings()["deployment"]
    if (
        cfg["policies"] != ["sft", "speed", "motor"]
        or cfg["requests"] % len(game.openings())
        or cfg["requests"] % cfg["batch"]
        or cfg["batch"] * len(cfg["policies"]) > 24
    ):
        raise ValueError("Unbalanced motor requests or batch")
    return cfg


def initial():
    choices = game.openings()
    return choices * (settings()["requests"] // len(choices))


def readings():
    draws = [dict(opening=[b]) for b in initial()]
    return dict(panels.schedule("live", draws, g.PIN), stage="readings", mode=g.mode("search"))


def origins():
    source = play.read(g.report("motor"))
    if (
        source["protocol"] != g.PIN
        or source["arm"] != "motor"
        or source["adapter"] == g.settings()["anchor"]
    ):
        raise ValueError("Expected the final torque adapter")
    return dict(
        base=study.settings()["revision"],
        sft=g.settings()["anchor"],
        speed=play.control.original()["adapter"],
        motor=source["adapter"],
        reference=g.settings()["reference"],
        updates=digest(g.report("motor")),
    )


def weights(training, motor):
    origin = origins()
    first, prior = assess.preparation(training, load=True)
    with league.lock(motor / "motor", verify=True):
        fitted = play.run("motor", motor)
        last = motor / "motor" / f"round-{len(fitted['rounds']) - 1:03}" / "adapter.safetensors"
        if (
            play.read(g.report("motor")) != fitted
            or first["base"] != origin["base"]
            or first["sft"] != origin["sft"]
            or first["league"] != origin["speed"]
            or first["updates"] != origin["reference"]
            or digest(last) != origin["motor"]
        ):
            raise ValueError("Different 120B weights or training trajectory")
        return dict(sft=prior["sft"], speed=prior["league"], motor=load_file(last))


def batch_path(root, index):
    return root / "actions" / f"batch-{index:03}.json.gz"


def prompts(root):
    stamp, records = panels.collect(root, readings())
    parents = initial()
    requests = panels.conditions("live")
    messages = [
        g.describe(b, s, rows[0]) for b, s, rows in zip(parents, requests, records, strict=True)
    ]
    diagnoses = [g.diagnosis(rows[0]) for rows in records]
    return stamp, messages, diagnoses


def proposals(root, *, respond=None, codec=None, reserve=10, emit=None):
    """Replay argmaxes against the recorded conditional distributions, including losing edits."""
    stamp, messages, faults = prompts(root)
    cfg = settings()
    n = cfg["requests"]
    units = cfg["policies"]
    width = cfg["batch"]
    parents = initial()
    identity = dict(
        protocol=g.PIN,
        models=origins(),
        source=digest(Path(__file__)),
        readings=stamp,
        assessor=study.identity([assess, generate, panels, play]),
    )
    selections = []
    hashes = []
    with league.lock(root / "actions", verify=respond is None):
        for j in range(0, n, width):
            path = batch_path(root, j)
            prompts_ = [v for v in messages[j : j + width] for _ in units]
            policies = units * width
            key = fingerprint(dict(arm=identity, first=j, batch=width))
            if not path.exists():
                if respond is None:
                    raise ValueError("Missing model decisions")
                cache.budget(root, reserve, 8_000_000)
                league.store(path, dict(key=key, output=respond(prompts_, policies)))
            row = league.restore(path)
            if row["key"] != key:
                raise ValueError("Changed models, protocol or batch index")
            out = row["output"]
            moves = assess.verify_greedy(out, prompts_, policies)
            if codec is not None and out["tokens"] != generate.context(codec, prompts_)[1].tolist():
                raise ValueError("Different tokenization")
            for offset in range(width):
                index = j + offset
                b = parents[index]
                first = offset * len(units)
                ids = range(first, first + len(units))
                codes = {k: str(moves[i]) for k, i in zip(units, ids, strict=True)}
                picks = {k: moves[i].apply(b).program for k, i in zip(units, ids, strict=True)}
                item = dict(
                    index=index,
                    opening=b.program,
                    diagnosis=faults[index],
                    codes=codes,
                    builds=picks,
                )
                selections.append(item)
                if emit is not None:
                    emit(
                        item,
                        messages[index],
                        {
                            k: dict(probabilities=out["probabilities"][i], tokens=out["tokens"][i])
                            for k, i in zip(units, ids, strict=True)
                        },
                    )
            hashes.append(digest(path))
            if respond is not None:
                print("Committed", j + width, "of", n, flush=True)
        if len(list((root / "actions").glob("batch-*.json.gz"))) != len(hashes):
            raise ValueError("Extra model decisions")
    return dict(**identity, receipts=hashes, requests=selections)


def locked(root, sha):
    if not sha or digest(SEAL) != sha:
        raise ValueError("Pass the published digest for the 96 direct repairs")
    record = play.read(SEAL)
    if proposals(root) != record:
        raise ValueError("Different torque edits or measurements")
    return record


def plan(book):
    rows = []
    units = settings()["policies"]
    for i, (q, b) in enumerate(zip(book["requests"], initial(), strict=True)):
        if i != q["index"] or b.program != q["opening"]:
            raise ValueError("Unexpected opening")
        groups = {"opening": [b]}
        for name in units:
            machine = program.Edit.parse(q["codes"][name]).apply(b)
            if machine.program != q["builds"][name]:
                raise ValueError("Invalid repair deployment")
            groups[name] = [machine]
        rows.append(groups)
    return panels.schedule("live", rows, fingerprint(book))


def resample():
    cfg = settings()
    n = cfg["requests"]
    rng = np.random.default_rng(cfg["seed"])
    width = len(game.openings())
    take = rng.integers(0, n // width, size=(g.settings()["analysis"]["resamples"], n))
    return take * width + np.arange(n) % width


def behaviors(book):
    rows = book["requests"]
    output = {}
    for k in settings()["policies"]:
        moves = [program.Edit.parse(row["codes"][k]) for row in rows]
        output[k] = dict(
            correct=sum(m.fault == row["diagnosis"] for m, row in zip(moves, rows, strict=True)),
            changed=sum(row["builds"][k] != row["opening"] for row in rows),
            unique_moves=len(set(tuple(m.values[1:]) for m in moves)),
            unique_machines=len(set(tuple(row["builds"][k]) for row in rows)),
            most_common_changes=[
                dict(program=list(action), count=count)
                for action, count in Counter(tuple(m.values[1:]) for m in moves).most_common(5)
            ],
        )
    equal = {
        f"{a}-{b}": sum(r["builds"][a] == r["builds"][b] for r in rows)
        for a, b in (("motor", "sft"), ("motor", "speed"), ("speed", "sft"))
    }
    return dict(policies=output, same_machine=equal)


def measure(root, sha):
    book = locked(root, sha)
    spec = plan(book)
    report, raw = panels.compare(
        spec,
        *panels.collect(root, spec),
        resample(),
        checks=[("sft", "opening"), ("speed", "opening"), ("speed", "sft")],
    )
    opening = game.openings()
    return dict(
        protocol=g.PIN,
        models=book["models"],
        selection=sha,
        behavior=behaviors(book),
        prompts=book["readings"],
        fine=report,
        comparison=report["paired"]["motor-sft"]["score"],
        by_opening=[
            dict(
                opening=b.program,
                scores={k: float(z["score"][i :: len(opening)].mean()) for k, z in raw.items()},
            )
            for i, b in enumerate(opening)
        ],
    )
