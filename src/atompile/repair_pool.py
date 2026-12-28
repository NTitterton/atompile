"""Build one set of unshaped repair labels from Rivals and two GPT-OSS leagues."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from . import guide
from . import repair_set as labels
from .snapshot import Snapshot

EDITIONS = ("rivals", "repairs", "repair-episodes")
NAMES = ("league", "reset")
ROUNDS, LANES, SHARED = 24, 12, 2
EXTRA = {"episode", "within_episode", "shared_id"}


def study(db, name):
    """Read complete training groups without consulting validation or test tables."""
    records = labels.rows(db, "decisions")
    replies = defaultdict(dict)
    for batch in db.batches("replies", "train"):
        for row in batch.to_pylist():
            key, i = row["id"], row["candidate"]
            if (
                key not in records
                or type(i) is not int
                or i not in range(1, 5)
                or i in replies[key]
            ):
                raise ValueError("Unexpected or duplicate proposal")
            replies[key][i] = row

    if len(records) != ROUNDS * LANES:
        raise ValueError("Expected a complete league")
    for step in range(ROUNDS):
        for lane in range(LANES):
            key = f"{name}.{step:03}.{lane:02}"
            if key not in records or len(replies[key]) != 4:
                raise ValueError("Missing decision or proposal")
            d = records[key]
            if (d["round"], d["lane"]) != (step, lane) or not d["prompt"].strip():
                raise ValueError("Wrong decision or empty prompt")
            yield d, [replies[key][i] for i in range(1, 5)]


def independent(long, short):
    """Require all 24 shared decisions and 96 replies to equal their source."""
    for a, b in zip(long, short, strict=True):
        d, proposals = b
        t = d["round"]
        shared = a[0]["id"] if t < SHARED else None
        if (a[0]["round"], a[0]["lane"]) != (t, d["lane"]):
            raise ValueError("Unpaired rounds")
        for old, new in zip([a[0], *a[1]], [d, *proposals], strict=True):
            if new["shared_id"] != shared or (new["episode"], new["within_episode"]) != divmod(
                t, 2
            ):
                raise ValueError("Incorrect episode or shared record")
            if shared is not None:
                original = {k: v for k, v in new.items() if k not in EXTRA}
                original["id"] = shared
                if original != old:
                    raise ValueError("Shared proposal or decision differs from the original")
        yield a
        if shared is None:
            yield b


def pooled(rivals, games):
    """Only the five physical fields affect the simulator. Preserve the raw diagnosis too."""
    decisions, targets, layout, cfg = rivals
    design = cfg["design"]
    groups = dict(labels.pairs(*rivals))
    contexts = {}

    def context(d, score):
        return d["parent"], d["installation"], d["diagnosis"], labels.grade(score)

    for prompt, g in groups.items():
        contexts[prompt] = context(decisions[g["decisions"][0]], g["scores"][g["hold"]])
        g["observations"] = [
            dict(id=i, candidate=targets[i]["candidate"], code=targets[i]["command"])
            for i in g["decisions"]
        ]

    for d, proposals in games:
        prompt = d["prompt"]
        physical = context(d, d["grade"])
        if contexts.setdefault(prompt, physical) != physical:
            raise ValueError("Repeated prompt with different physics or parent grade")
        if prompt not in groups:
            b = d["parent"]
            keep = f"{d['diagnosis']:03}{b['driver']:03}{b['follower']:03}000000000"
            if labels.command(d, keep, layout, design) != b:
                raise ValueError("Inconsistent hold")
            groups[prompt] = dict(
                decisions=[], hold=keep, scores={keep: d["grade"]}, observations=[]
            )
        g = groups[prompt]
        g["decisions"].append(d["id"])
        for a in proposals:
            code = a["code"]
            if not re.fullmatch(r"[0-9]{18}", code) or int(code[:3]) not in layout["axes"][0]:
                raise ValueError("Invalid sampled answer")
            fixed = f"{d['diagnosis']:03}" + code[3:]
            geometry = labels.command(d, fixed, layout, design)
            score = labels.grade(a["grade"])
            if (
                geometry != a["build"]
                or a["correct_diagnosis"] != (fixed == code)
                or (geometry == d["parent"] and score != d["grade"])
                or g["scores"].setdefault(fixed, score) != score
            ):
                raise ValueError("Inconsistent command, diagnosis or score")
            g["observations"].append(dict(id=d["id"], candidate=a["candidate"], code=code))

    for prompt, g in groups.items():
        record = labels.ranked(prompt, g["decisions"], g["hold"], g["scores"])
        yield prompt, dict(**record, observations=g["observations"])


def build_pool(source, dest, *, minimum=0.0):
    """Use sibling releases and the digests in this installation of AtomPile."""
    refs = guide.read()["editions"]
    source, dest = Path(source), Path(dest)
    folders = (source, source.parent / "repairs", source.parent / "repair-episodes")
    inputs = [
        Snapshot(path, sha256=refs[key]["manifest"])
        for key, path in zip(EDITIONS, folders, strict=True)
    ]
    labels.check_destination(dest, minimum, *inputs)
    base, league, reset = inputs
    rivals = labels.rivals(base)
    game = rivals[2]
    for db in (league, reset):
        layout = json.loads(labels.provenance(db, "layout.json").read_bytes())
        if (
            any(layout[k] != game[k] for k in ("game", "conditions", "fields", "diagnoses"))
            or layout["legal"] != game["axes"]
            or db.files["provenance/Diamond_Machine_Parts.LICENSE"]
            != base.files["provenance/Diamond_Machine_Parts.LICENSE"]
            or (db is reset and layout["repairs"] != league.sha256)
        ):
            raise ValueError("Different repair game or lineage")
    paired = independent(study(league, NAMES[0]), study(reset, NAMES[1]))
    return labels.publish(
        base,
        dest,
        pooled(rivals, paired),
        minimum,
        version="atompile-pooled-repairs-v1",
        parent={k: refs[k]["manifest"] for k in EDITIONS},
        source={
            k: "https://huggingface.co/datasets/nicktitterton/atompile/tree/" + refs[k]["revision"]
            for k in EDITIONS
        },
        shared_decisions_excluded=SHARED * LANES,
        diagnosis="Replace the first field by the measured parent diagnosis. observations in measurements.jsonl retain each original answer.",
    )
