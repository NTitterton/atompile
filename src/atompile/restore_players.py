"""Rank actions on restored interiors with the already published chain designers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import cut_deletions as old
from . import restored_paths as r
from .fetch import digest

trial = r.cut
ENCODED = "b8303067fecdb219c3c2a2ee466bac428be8348cf6070575c7e44aa26d2df269"
PAST_LIST = Path("reports/four-cuts-list.json")
PAST = Path("reports/four-cuts-choices.json")
WIDTH = r.REMOVALS + r.RESTORES
PLAYERS = trial.PLAYERS + tuple(old.TRAINED)
TOP = 32
LIMIT = 1_500_000


def source():
    paths = (
        Path("src/atompile/restore_players.py"),
        Path("src/nanollm/workshop/restore_players.py"),
        Path("scripts/workshop/restore_players.py"),
    )
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("Missing player sources")
    return {path.as_posix(): digest(path) for path in paths}


def history(cfg):
    def get(path):
        return r.read(path, cfg["sources"][str(path)], LIMIT)

    features = get(PAST_LIST)["features"]
    votes = get(PAST)
    if (
        votes["protocol"] != trial.PIN
        or votes["manifest"] != trial.MODEL
        or votes["plan"] != cfg["sources"][str(PAST_LIST)]
        or votes["order"] != list(old.READS)
        or len(features["labels"]) != r.REMOVALS
    ):
        raise ValueError("Changed historical design file")
    return features, votes


def alignment(f, prompt, prior, previous):
    labels = f["labels"]
    expected = previous["prompt"]
    if (
        f["chains"][: r.REMOVALS] != prior["chains"]
        or f["ppm"][: r.REMOVALS] != prior["loss_ppm"]
        or labels != list(r.panel(f).labels)
        or len(labels) != WIDTH
        or set(prompt) != {"ids", "tokenizer", "revision"}
        or r.stamp(prompt["ids"]) != ENCODED
        or prompt["revision"] != expected["revision"]
        or prompt["tokenizer"] != expected["tokenizer"]
    ):
        raise ValueError("Different path inputs")
    codes = [labels.index(k) for k in prior["labels"]]
    if [prompt["ids"][j] for j in codes] != expected["ids"]:
        raise ValueError("Different historical input IDs")
    return codes


def decode(raw, indices, previous):
    """Use the original two-logit decoder in chunks, then compare all prior reads."""
    if set(raw) != set(old.READS) or any(
        type(x) is not list or len(x) != WIDTH for x in raw.values()
    ):
        raise ValueError("Incomplete set of model scores")
    blocks = []
    for j in range(0, WIDTH, r.REMOVALS):
        pieces = {name: v[j : j + r.REMOVALS] for name, v in raw.items()}
        blocks.append(old.decode(pieces, min(WIDTH - j, r.REMOVALS)))
    outputs = {k: np.concatenate([b[k] for b in blocks]) for k in old.READS}
    earlier = old.decode(previous["raw"]["logits"], r.REMOVALS)
    for k, v in outputs.items():
        if v[indices].tobytes() != earlier[k].tobytes():
            raise ValueError("A previous removal did not reproduce")
    return outputs


def scores(features, data):
    catalog = r.panel(features)
    order = catalog.index[0]
    frozen = data["base"]
    points = {
        "base": (frozen[:, 0] - frozen[:, 1]).astype(np.float64)[order],
        "prior": catalog.fixed()[order],
        "unrounded": np.asarray(features["ppm"]) * np.array([v[0] for v in features["chains"]]),
    }
    for arm in old.ARMS:
        seeds = []
        for seed in trial.policies.SEEDS:
            name = f"bounded-{arm}-{seed}"
            points[name] = trial.policies.policy(catalog, data[name], frozen)[order]
            seeds.append(points[name])
        points[arm] = np.mean(np.stack(seeds), axis=0, dtype=np.float64)
    if set(points) != set(PLAYERS) - {"springs"} or any(
        z.shape != (WIDTH,) or not np.all(np.isfinite(z)) for z in points.values()
    ):
        raise ValueError("Wrong score panel")
    return points


def recover(cfg, f, prompt, raw):
    if (
        set(raw) != {"logits", "hidden", "torch", "cuda"}
        or type(raw["hidden"]) is not str
        or len(raw["hidden"]) != 64
        or any(ch not in "0123456789abcdef" for ch in raw["hidden"])
    ):
        raise ValueError("Invalid model receipt")
    prior, ref = history(cfg)
    indices = alignment(f, prompt, prior, ref)
    values = decode(raw["logits"], indices, ref)
    points = scores(f, values)
    anchors, seeds = old.combine(prior, ref["raw"]["logits"])
    for k, v in (anchors | seeds).items():
        if not np.array_equal(points[k][: r.REMOVALS], v):
            raise ValueError("Changed scoring on the historical removals")
    return points


def name(action):
    if (
        len(action) != 6
        or any(type(i) is not int for i in action)
        or tuple(action[:5]) != tuple(sorted(set(action[:5])))
        or not 0 <= action[0] <= action[4] < r.REMOVALS
        or not 0 <= action[5] < r.RESTORES
    ):
        raise ValueError("Invalid restoration ID")
    return "restore-" + "-".join(f"{i:02d}" for i in action)


def score(row, values):
    if values is None:
        return row["margin"]
    k = row["paths"]
    return trial.combined(values, (*k[:5], k[5] + r.REMOVALS))


def ordered(rows, values):
    def priority(i):
        value = score(i, values)
        return value is None, -value if value is not None else 0, i["paths"]

    return sorted((x for x in rows if x["status"] == "eligible"), key=priority)


def shortlist(cfg, rows, points):
    jobs = {}
    players = {}

    def keep(row):
        label = name(row["paths"])
        request = dict(paths=row["paths"], carbon_sha256=row["carbon_sha256"])
        if jobs.setdefault(label, request) != request:
            raise ValueError("Repeated action name")
        return label

    for key in PLAYERS:
        x = None if key == "springs" else points[key]
        ranked = ordered(rows, x)
        if len(ranked) < TOP:
            raise ValueError("Too few eligible placements")
        winning = score(ranked[0], x)
        rec = dict(
            first=keep(ranked[0]),
            score=winning,
            ties=sum(score(v, x) == winning for v in ranked),
            ranking=r.stamp([v["paths"] for v in ranked]),
            shortlist=[name(v["paths"]) for v in ranked[:TOP]],
        )
        if key in cfg["shortlist"]:
            rec["four"] = [keep(v) for v in ranked[:4]]
        if key in cfg["refine"]:
            best = ordered(ranked[:TOP], None)[0]
            rec["refined"] = keep(best)
            rec["rank"] = 1 + rec["shortlist"].index(rec["refined"])
        players[key] = rec
    if len(jobs) > len(PLAYERS) + 3 * 3 + 3 or len(
        {row["carbon_sha256"] for row in jobs.values()}
    ) != len(jobs):
        raise ValueError("Repeated geometry or exceeded the trial budget")
    return players, jobs


def decide(pin, observed):
    cfg = r.config()
    f, rows = r.locked(pin)
    if (
        set(observed) != {"features", "program", "protocol", "prompt", "raw"}
        or observed["features"] != r.stamp(f)
        or observed["program"] != source()
        or observed["protocol"] != r.PIN
    ):
        raise ValueError("Different model or geometry sources")
    points = recover(cfg, f, observed["prompt"], observed["raw"])
    players, jobs = shortlist(cfg, rows, points)
    return dict(
        version="restored-paths-choices-1",
        protocol=r.PIN,
        inventory=pin,
        adapter=trial.MODEL,
        traversals=2,
        contexts=WIDTH,
        original=r.REMOVALS,
        logits=WIDTH * len(old.READS) * 2,
        record=observed,
        scores={k: x.tolist() for k, x in points.items()},
        players=players,
        jobs=jobs,
    )


def locked(pin):
    doc = r.read(r.PICKS, pin, LIMIT)
    rebuilt = decide(doc["inventory"], doc["record"])
    if r.encode(rebuilt) != r.PICKS.read_bytes():
        raise ValueError("Different decisions on CPU replay")
    return doc
