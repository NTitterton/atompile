"""Preference pairs from four sibling replies on the same actual measurements."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint, save
from nanollm.posttrain import optimize, progress
from nanollm.rival import league, program

from . import credit, filtered, head, onpolicy, study, supervised

PAIRS = Path("reports/repair-pairs.json.gz")
COLS = ["id", "candidate", "code", "grade"]


def pair(rows, margin):
    """Prefer the largest gap. Earlier choices win a tie, irrespective of data order."""
    if (
        len(rows) != 4
        or len({r["id"] for r in rows}) != 1
        or {r["candidate"] for r in rows} != {1, 2, 3, 4}
    ):
        raise ValueError("Need four siblings in the same state")
    for row in rows:
        program.Edit.parse(row["code"])
        if not math.isfinite(row["grade"]):
            raise ValueError("Expected a measured score")
    eligible = []
    for a in rows:
        for b in rows:
            gap = a["grade"] - b["grade"]
            if a["code"] == b["code"] and gap != 0:
                raise ValueError("Same actions on this installation have different scores")
            if a["code"][:3] == b["code"][:3] and gap >= margin:
                eligible.append((-gap, a["candidate"], b["candidate"]))
    if not eligible:
        return None
    _, good, bad = min(eligible)
    ordered = sorted(rows, key=lambda r: r["candidate"])
    return dict(
        id=ordered[0]["id"],
        winner=good,
        loser=bad,
        codes=[ordered[i - 1]["code"] for i in (good, bad)],
        scores=[ordered[i - 1]["grade"] for i in (good, bad)],
    )


def inventory(rows):
    cfg = study.settings()["league"]
    by_id = defaultdict(list)
    for v in rows:
        by_id[v["id"]].append({k: v[k] for k in COLS})
    plan = credit.settings()["preference"]
    pairs = []
    for step in range(cfg["rounds"]):
        batch = []
        for lane in range(cfg["lanes"]):
            key = f"league.{step:03}.{lane:02}"
            row = pair(by_id.pop(key, []), plan["margin"])
            if row is not None:
                batch.append(row)
        pairs.append(batch)
    if by_id:
        raise ValueError("Unexpected sibling group")
    return dict(protocol=credit.PIN, rounds=pairs, count=sum(map(len, pairs)))


def training(root, origin):
    from . import experience

    for _, tables in experience.trajectory(root / "league", origin):
        yield from tables["replies"].select(COLS).to_pylist()


def published(db):
    for b in db.batches("replies", "train", columns=COLS):
        yield from b.to_pylist()


def table(root, origin, verify=True):
    data = inventory(training(root, origin))
    if verify and not PAIRS.is_file():
        raise ValueError("Missing preference pair inventory")
    league.store(PAIRS, data)
    return data


def indices(batch, step, codes):
    """Flatten winner then loser within each pair, using only this round's prompt."""
    index = []
    seen = set()
    for p in batch:
        lane = int(p["id"].split(".")[-1])
        if (
            p["id"] != f"league.{step:03}.{lane:02}"
            or lane in seen
            or not 0 <= lane < len(codes) // 4
        ):
            raise ValueError("Unpaired or repeated prompt")
        seen.add(lane)
        ids = [lane * 4 + p[k] - 1 for k in ("winner", "loser")]
        if (
            any(i // 4 != lane for i in ids)
            or [codes[i] for i in ids] != p["codes"]
            or codes[ids[0]][:3] != codes[ids[1]][:3]
        ):
            raise ValueError("Unexpected sampled actions or diagnosis")
        index.extend(ids)
    return index


def batch_tape(root, step, proof):
    folder = root / "league" / f"round-{step:03}"
    commit = folder / "commit.json"
    path = folder / "actions.safetensors"
    if (
        digest(commit) != proof
        or digest(path) != json.loads(commit.read_bytes())["files"][path.name]
    ):
        raise ValueError("Unrelated rollout states")
    return onpolicy.expand(load_file(path), 4)


def differences(editor, tape, group):
    """Exact stored incremental states. No gradient for the shared diagnosis."""
    if not group or len(group) % 2:
        raise ValueError("Need complete pairs")
    device = editor.tokens.device
    n = tape.lengths[group] + head.N_FIELDS - 1
    logits = editor.multi(tape.hidden[group].to(device), n.to(device))
    ll = -supervised.losses(logits, tape.choices[group].to(device))[:, 1:].sum(-1)
    return ll[::2] - ll[1::2]


def objective(current, reference, beta):
    if (
        current.ndim != 1
        or current.shape != reference.shape
        or not 0 < beta <= 1
        or not len(current)
    ):
        raise ValueError("Invalid pairwise likelihoods")
    return F.softplus(-beta * (current - reference.detach()))


def update(editor, optimizer, tape, index, base, cfg, check):
    # Microbatches include both siblings so no computation graph spans batches.
    pairs = len(index) // 2
    chunks = supervised.chunks(index, study.settings()["supervise"]["microbatch"])
    if not pairs or len(base) != len(chunks):
        raise ValueError("Incomplete preference round")
    optimizer.zero_grad(set_to_none=True)
    loss = shift = 0.0
    for group, anchor in zip(chunks, base, strict=True):
        check()
        now = differences(editor, tape, group)
        cost = objective(now, anchor.to(now.device), cfg["beta"]).sum() / pairs
        cost.backward()
        loss += float(cost.detach())
        shift += float((now.detach().cpu() - anchor).sum()) / pairs
        del now, cost
    norm = torch.nn.utils.clip_grad_norm_(
        editor.trained(), study.settings()["league"]["clip"], error_if_nonfinite=True
    )
    optimizer.step()
    return dict(pairs=pairs, mean_loss=loss, mean_log_ratio_change=shift, norm=float(norm))


def recipe(root, out, origin, data):
    anchor = filtered.chosen(root, out, "gain")
    return dict(
        source=study.identity([filtered, credit, head, supervised, onpolicy, optimize, progress]),
        script=digest(Path(__file__)),
        protocol=credit.PIN,
        original=origin,
        anchor=digest(anchor),
        pairs=fingerprint(data),
    )


@torch.no_grad()
def score_reference(editor, parts, load, check):
    out = {}
    for step, pairs in parts:
        tape = load(step)
        groups = indices(pairs, step, tape.codes)
        out[step] = []
        for group in supervised.chunks(groups, study.settings()["supervise"]["microbatch"]):
            check()
            out[step].append(differences(editor, tape, group).cpu())
        del tape
    return out


def train(folder, editor, rounds, proof, load, check, *, pause=None):
    cfg = credit.settings()["preference"]
    parts = [(step, batch) for step, batch in enumerate(rounds) if batch]
    if not parts:
        raise ValueError("No informative sibling pairs")
    # Take this snapshot before restoring any interrupted optimization state.
    reference = score_reference(editor, parts, load, check)
    engine = SimpleNamespace(
        decoder=editor,
        optimizer=supervised.optimize_for(editor, study.settings()["league"]),
        phase="preference",
        steps=[parts] * cfg["epochs"],
    )
    folder.mkdir(exist_ok=True, parents=True)
    stamp = progress.initialize(folder, proof)

    def record(epoch, updates):
        path = folder / f"epoch-{epoch}.safetensors"
        editor.checkpoint(path)
        return dict(epoch=epoch, updates=updates, sha256=digest(path))

    if (folder / "latest.json").is_file():
        history, updates, _ = progress.resume(engine, folder, stamp)
    else:
        history, updates = [record(0, [])], []
        if history[0]["sha256"] != proof["anchor"]:
            raise ValueError("Preference training must start from Gain")
        progress.checkpoint(engine, folder, stamp, history, updates, [])
    for e in range(len(history), cfg["epochs"] + 1):
        for step, batch in parts[len(updates) :]:
            tape = load(step)
            picked = indices(batch, step, tape.codes)
            result = update(editor, engine.optimizer, tape, picked, reference[step], cfg, check)
            del tape
            updates.append(dict(round=step, **result))
            print(e, step, result, flush=True)
            progress.checkpoint(engine, folder, stamp, history, updates, [])
            if pause == (e, step):
                return None
        history.append(record(e, updates))
        updates = []
        progress.checkpoint(engine, folder, stamp, history, updates, [])
    doc = dict(
        protocol=proof,
        recipe=stamp,
        epochs=history,
        updates=cfg["epochs"] * len(parts),
        adapter=history[-1]["sha256"],
    )
    save(folder / "fit.json", doc)
    return doc


def fit(root, out, origin, data, net, codec, check):
    seal = recipe(root, out, origin, data)
    editor = head.build(net, codec, head.Tuning(**study.settings()["tuning"]))
    editor.restore(load_file(filtered.chosen(root, out, "gain")))
    history = json.loads((root / "league/league.json").read_bytes())["rounds"]

    def load(step):
        return batch_tape(root, step, history[step]["seal"])

    return train(out / "preference", editor, data["rounds"], seal, load, check)


def chosen(root, out, origin, data):
    folder = out / "preference"
    expected = recipe(root, out, origin, data)
    doc = json.loads((folder / "fit.json").read_bytes())
    recipe_path = folder / "recipe.json"
    history = doc["epochs"]
    count = credit.settings()["preference"]["epochs"]
    steps = [(s, len(rows)) for s, rows in enumerate(data["rounds"]) if rows]
    if (
        doc["protocol"] != expected
        or json.loads(recipe_path.read_bytes()) != expected
        or doc["recipe"] != digest(recipe_path)
        or len(history) != count + 1
        or not steps
        or doc["updates"] != len(steps) * count
        or history[0]["sha256"] != expected["anchor"]
        or history[-1]["sha256"] != doc["adapter"]
    ):
        raise ValueError("Unexpected preference history")
    for e, row in enumerate(history):
        if (
            row["epoch"] != e
            or row["sha256"] != digest(folder / f"epoch-{e}.safetensors")
            or [(v["round"], v["pairs"]) for v in row["updates"]] != (steps if e else [])
            or not all(
                math.isfinite(v[k])
                for v in row["updates"]
                for k in ("mean_loss", "norm", "mean_log_ratio_change")
            )
        ):
            raise ValueError("Unexpected preference checkpoint")
    return folder / f"epoch-{count}.safetensors"
