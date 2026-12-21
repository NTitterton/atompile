"""Train GPT-OSS output adapters on matched placement labels, then run the same league."""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import time
from collections import Counter, defaultdict
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import placement_states as states
import torch
from teach_robust import clear_caches

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from atompile.workspace import restore
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import adapter, learn, moving_arena, optimize
from nanollm.posttrain.encode import ACTION_ID
from nanollm.posttrain.validity import invalid_nll

SETTINGS = Path("configs/placement-study.json")
DEFAULT = Path("runs/placement-study")
SELECTIONS = ("sft", "last", "selected")


def inputs(data, role, head, root, *, need_lengths=True):
    rows = []
    hidden = []
    outside = []
    maximum = []
    lengths = []
    inputs = {}
    for task in states.PLACEMENTS:
        ds = states.features(data, task, role)
        t, meta = states.recover(ds, task, role, root, data.sha256)
        inputs[task] = meta
        order = torch.zeros(len(ds.rows), dtype=torch.long)
        for batch in ds.batches if need_lengths else ():
            # Match prompt tokens exactly, including different lengths within a padded batch.
            with states.safe_open(batch.path, framework="pt", device="cpu") as f:
                measured = f.get_tensor("lengths")
            if measured.shape != (len(batch.indexes),) or measured.sum().item() != batch.tokens:
                raise ValueError("Changed token counts")
            order[batch.indexes] = measured
        lengths.append(order)
        rows.extend(ds.rows)
        hidden.append(t["hidden"])
        outside.append(t["other"])
        maximum.append(t["max_other"])
    replay = adapter.Replay(rows, torch.cat(hidden), torch.cat(outside), list(inputs.values()))
    b = learn.Batch(replay, head, "cpu")
    b.max_other = torch.cat(maximum)
    b.lengths = torch.cat(lengths) if need_lengths else None
    if len({r.id for r in rows}) != len(rows) or any(r.task not in states.PLACEMENTS for r in rows):
        raise ValueError("Repeated or unknown placement prompt")
    b.identity = inputs
    return b


def supervision(train, labels):
    """Recover the exact hard labels. Use each stored float32 score only in its own menu."""
    values = torch.full_like(train.native, -torch.inf)
    order = {r.id: k for k, r in enumerate(train.rows)}
    robust = torch.empty(len(train), dtype=torch.long)
    solved = torch.zeros(len(train), dtype=torch.bool)
    for batch in labels.batches("grids", "train", batch_size=128):
        for record in batch.to_pylist():
            i = order.pop(record["id"])
            row = train.rows[i]
            if (
                record["task"] != row.task
                or record["prompt"] != row.prompt
                or row.split != "train"
                or record["legal_codes"] != list(row.actions)
                or record["nominal_target"] != row.answer
            ):
                raise ValueError("Different placement in the training grids")
            u = np.asarray(record["values"]).reshape(len(row.actions), record["conditions"])
            score = (
                0.25 * u[:, record["nominal_column"]] + 0.25 * u.mean(axis=1) + 0.5 * u.min(axis=1)
            )
            legal = [ACTION_ID[k] for k in row.actions]
            values[i, legal] = torch.tensor(score, dtype=values.dtype)
            best = int(score.argmax())
            answer = record["robust_target"]
            if answer is not None:
                if (
                    answer != row.actions[best]
                    or record["pass_masks"][best].bit_count() != record["conditions"]
                ):
                    raise ValueError("New target differs from the best short score")
                solved[i] = True
            robust[i] = legal[best]
    if order or not torch.equal(torch.isfinite(values), train.allowed) or int(solved.sum()) != 8563:
        raise ValueError("Mismatch between label coverage and prompts")
    train.robust, train.solved, train.payoffs = robust, solved, values


def arena(batch):
    games = []
    for row in batch.rows:
        g = moving_arena.game_for(row)
        if g.actions != row.actions or row.answer != g.teacher:
            raise ValueError("Changed evaluation menu")
        games.append(
            (np.array([ACTION_ID[a] for a in row.actions]), g.robust, g.feasible.all(axis=1))
        )
    return games


def play_table(batch):
    class Outcomes:
        def __getitem__(self, i):
            r = batch.rows[i]
            game = moving_arena.game_for(r)
            if r.answer != game.teacher:
                raise ValueError("Changed play table")
            return game

    return learn.Referee(batch, Outcomes())


def games(data, heldout, play=None):
    """Restore only the required simulator partitions and clear path-dependent caches."""
    roles = ("test",) if play is None else ("train", "validation")
    with TemporaryDirectory(prefix="placement-games-") as work:
        root = Path(work) / "study"
        restore(data.root, root, states.PLACEMENTS, roles, sha256=data.sha256)
        clear_caches()
        try:
            with chdir(root):
                heldout.games = arena(heldout)
                if play is not None:
                    return play_table(play)
        finally:
            clear_caches()


def measure(choices, weights):
    """Same geometry weighting as the published mechanical placement score."""
    tasks = {}
    score = 0.0
    for task, w in weights.items():
        group = defaultdict(list)
        rows = [r for r in choices if r["task"] == task]
        for r in rows:
            group[r["group"]].append(r["utility"])
        u = float(np.mean([np.mean(v) for v in group.values()]))
        tasks[task] = dict(
            requests=len(rows),
            utility=u,
            passes=sum(r["passed"] for r in rows),
            solvable=sum(r["solvable"] for r in rows),
            possible_top5=sum(r["pass_top5"] for r in rows),
            legal_mass=float(np.mean([r["legal_mass"] for r in rows])),
            legal_greedy=sum(r["legal_greedy"] for r in rows),
        )
        score += w * (1 + u) / 2
    if not 0 <= score <= 1 or sum(t["requests"] for t in tasks.values()) != len(choices):
        raise ValueError("Invalid aggregate")
    return dict(score=score, tasks=tasks)


@torch.no_grad()
def assess(model, batch, cfg):
    # Score exactly the folded adapter form used for deployment.
    w = model.matrices()
    logits = batch.native + (batch.hidden.float() @ w["A"].T) @ w["B"].T
    if not torch.isfinite(logits).all() or model.softcap:
        raise ValueError("Expected finite GPT-OSS logits")
    legal = logits.masked_fill(~batch.allowed, -torch.inf)
    mass = (-invalid_nll(logits, batch.other, batch.allowed)).exp().tolist()
    # Be conservative if a background token ties the maximum adapted logit.
    top = legal.amax(1) > torch.maximum(
        batch.max_other, logits.masked_fill(batch.allowed, -torch.inf).amax(1)
    )
    raw = logits.numpy()
    choices = []
    for i, (row, game) in enumerate(zip(batch.rows, batch.games, strict=True)):
        indices, u, ok = game
        order = np.argsort(-raw[i, indices], kind="stable")
        j = order[0]
        choices.append(
            dict(
                id=row.id,
                task=row.task,
                group=row.group,
                code=row.actions[j],
                utility=float(u[j]),
                passed=bool(ok[j]),
                solvable=bool(ok.any()),
                pass_top5=bool(ok[order[:5]].any()),
                legal_mass=mass[i],
                legal_greedy=bool(top[i]),
            )
        )
    return measure(choices, cfg["selection"]), choices


def cohort(train, arm, c):
    keep = train.solved if arm.endswith("_subset") else torch.ones(len(train), dtype=torch.bool)
    ids = torch.where(keep)[0]
    tags = [r.task for r in train.rows]
    counts = Counter(tags[i] for i in ids.tolist())
    total = sum(c["weight"].values())
    weights = torch.tensor([len(ids) * c["weight"][k] / total / counts[k] for k in tags])
    if not torch.isclose(weights[ids].mean(), torch.tensor(1.0)):
        raise ValueError("Bad supervision weights")
    y = train.target if arm.startswith("nominal_") else train.robust
    soft = (train.payoffs / c["temperature"]).softmax(1) if arm == "soft_all" else None
    return ids, weights, y, soft


def supervised(model, train, arm, c):
    pool, weight, target, soft = cohort(train, arm, c)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["decay"])
    for epoch in range(1, c["epochs"] + 1):
        t = time.monotonic()
        loss = 0.0
        updates = 0
        for ids in pool[torch.randperm(len(pool))].split(c["batch"]):
            logits = model(train.hidden[ids], train.native[ids])
            if soft is None:
                ce = adapter.cross_entropy(
                    logits, train.other[ids], train.allowed[ids], target[ids], c["full_weight"]
                )
            else:
                ce = soft_loss(
                    logits, train.other[ids], train.allowed[ids], soft[ids], c["full_weight"]
                )
            objective = ce * weight[ids]
            learn.update(model, optimizer, objective.mean())
            loss += float(objective.detach().sum())
            updates += 1
        yield dict(
            epoch=epoch,
            updates=updates,
            loss=loss / len(pool),
            prompts=len(pool),
            tokens=int(train.lengths[pool].sum()),
            seconds=time.monotonic() - t,
        )


def soft_loss(logits, other, allowed, target, full_weight):
    legal = logits.masked_fill(~allowed, -torch.inf).logsumexp(-1)
    full = torch.logaddexp(logits.logsumexp(-1), other)
    return (1 - full_weight) * legal + full_weight * full - (target * logits).sum(-1)


def play_league(model, play, referee, c):
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["decay"])

    def snapshot():
        return learn.probabilities(play.project(model), play.allowed, c["temperature"])

    league = [snapshot()]
    for epoch in range(1, c["epochs"] + 1):
        t = time.monotonic()
        totals = Counter()
        for ids in torch.randperm(len(play)).split(c["batch"]):
            scores = model(play.hidden[ids], play.native[ids])
            policy = learn.probabilities(scores, play.allowed[ids], c["temperature"])
            moves, reward, _, _ = optimize.sampled_match(policy, ids, referee, league, c["group"])
            loss, kl, entropy = learn.gradient_loss(
                policy, moves, reward, league[0][ids], c["kl"], c["entropy"]
            )
            nll = invalid_nll(scores, play.other[ids], play.allowed[ids]).mean()
            learn.update(model, optimizer, loss + c["format_weight"] * nll)
            totals.update(
                updates=1,
                duels=reward.numel(),
                wins=int((reward > 0).sum()),
                ties=int((reward == 0).sum()),
                kl=float(kl) * len(ids),
                entropy=float(entropy) * len(ids),
                format_loss=float(nll.detach()) * len(ids),
            )
        for k in ("kl", "entropy", "format_loss"):
            totals[k] /= len(play)
        league.append(snapshot())
        yield dict(
            epoch=epoch,
            prompts=len(play),
            tokens=int(play.lengths.sum()),
            seconds=time.monotonic() - t,
            **totals,
        )


def recipe(cfg):
    import teach_robust

    from nanollm.posttrain import arena as static_games
    from nanollm.posttrain import encode, validity

    files = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                states,
                learn,
                adapter,
                validity,
                static_games,
                moving_arena,
                optimize,
                encode,
                teach_robust,
            )
        ),
    ]
    return dict(cfg=cfg, scripts={p.name: digest(p) for p in files})


def records(root, arm, seed, context):
    folder = root / arm / str(seed)
    data = json.loads((folder / "run.json").read_bytes())
    if (data["arm"], data["seed"], data["context"]) != (arm, seed, context):
        raise ValueError("Incompatible replica")
    for k in SELECTIONS:
        ckpt = data["weights"][k]
        if (
            ckpt["sha256"] != digest(folder / (k + ".safetensors"))
            or ckpt["summary"] not in data["history"]
        ):
            raise ValueError("Changed checkpoint")
    return data


def train_one(root, arm, seed, train, valid, play, referee, head, cfg, context):
    folder = root / arm / str(seed)
    note = folder / "run.json"
    if note.exists():
        return records(root, arm, seed, context)
    history = []
    weights = {}

    def keep(stage, model, stats):
        path = folder / (stage + ".safetensors")
        model.checkpoint(path)
        actual, _ = assess(adapter.SparseLoRA.read(path, head), valid, cfg)
        if actual != stats["validation"]:
            raise ValueError("Save/reload changes validation scores")
        weights[stage] = dict(sha256=digest(path), summary=stats)

    torch.manual_seed(seed)
    model = train.init_model(cfg["sft"], head)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(arm, seed, "parameters", count, flush=True)
    best = None
    best_model = None
    for phase in ("sft", "rl"):
        if phase == "sft":
            it = supervised(model, train, arm, cfg[phase])
        else:
            model = copy.deepcopy(best_model)
            torch.manual_seed(seed + 1000)
            it = play_league(model, play, referee, cfg[phase])
        for out in it:
            summary, _ = assess(model, valid, cfg)
            row = dict(phase=phase, validation=summary, **out)
            history.append(row)
            if best is None or summary["score"] > best["validation"]["score"]:
                best = row
                best_model = copy.deepcopy(model)
            print(
                arm,
                seed,
                phase,
                row["epoch"],
                round(summary["score"], 6),
                round(row["seconds"], 2),
                flush=True,
            )
        if phase == "sft":
            keep("sft", best_model, best)
    keep("last", model, history[-1])
    keep("selected", best_model, best)
    atomic_json(
        note,
        dict(
            arm=arm, seed=seed, parameters=count, context=context, history=history, weights=weights
        ),
    )
    return records(root, arm, seed, context)


def ranking(runs, cfg):
    scores = {}
    for arm in cfg["arms"]:
        rows = [r for r in runs if r["arm"] == arm]
        if [r["seed"] for r in rows] != cfg["seeds"]:
            raise ValueError("Missing paired runs")
        values = [r["weights"]["selected"]["summary"]["validation"]["score"] for r in rows]
        if not np.isfinite(values).all():
            raise ValueError("Invalid validation")
        scores[arm] = dict(mean=float(np.mean(values)), seed=rows[int(np.argmax(values))]["seed"])
    return dict(arms=scores, winner=max(scores, key=lambda k: scores[k]["mean"]))


def run(args):
    cfg = json.loads(SETTINGS.read_bytes())
    data = Snapshot(args.machines, sha256=cfg["machines"])
    labels = Snapshot(args.labels, sha256=cfg["labels"])
    head = adapter.Readout.load(states.FOLDER)
    batches = {}
    for role in states.VALIDATION:
        b = inputs(data, role, head, args.states)
        print("Loaded", role, len(b), int(b.lengths.sum()), flush=True)
        batches[role] = b
    train, valid, play = batches["train"], batches["validation"], batches["play"]
    if (len(train), len(valid), len(play)) != (14008, 1232, 13008):
        raise ValueError("Changed population")
    adapter.check_disjoint(train, valid, play)
    supervision(train, labels)
    print("Restoring validation and play tables", flush=True)
    referee = games(data, valid, play)
    if args.check:
        model = train.init_model(cfg["sft"], head)
        for arm in cfg["arms"]:
            pool, w, y, soft = cohort(train, arm, cfg["sft"])
            assert len(pool) > 0 and torch.isfinite(w).all() and train.allowed[pool, y[pool]].all()
        assert torch.isfinite(train.loss(model, pool[:8], cfg["sft"]["full_weight"])).all()
        print("Training shapes validated", flush=True)
        return
    inputs_info = dict(
        recipe=recipe(cfg),
        splits={k: b.identity for k, b in batches.items()},
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    context = fingerprint(inputs_info)
    runs = []
    for arm in cfg["arms"]:
        for seed in cfg["seeds"]:
            runs.append(
                train_one(args.out, arm, seed, train, valid, play, referee, head, cfg, context)
            )
    rank = ranking(runs, cfg)
    lock = dict(
        phase="selected",
        machines=data.sha256,
        inputs=inputs_info,
        context=context,
        runs=[dict(arm=r["arm"], seed=r["seed"], sha256=fingerprint(r)) for r in runs],
        ranking=rank,
    )
    path = args.out / "selection.json"
    if path.exists() and json.loads(path.read_bytes()) != lock:
        raise ValueError("Refusing to replace a different selection")
    atomic_json(path, lock)
    print("Locked", digest(path), rank, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--labels", type=Path, default=Path("artifacts/experiments/robust"))
    p.add_argument("--states", type=Path, default=states.STATES)
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--threads", type=int, choices=range(1, 5), default=2)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if any(
        args.out.resolve().is_relative_to(p.resolve())
        for p in (args.machines, args.labels, args.states)
    ):
        p.error("Choose a separate run folder")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    # A delayed transfer or reconnect must never launch a second fit in this directory.
    with (args.out / ".fit.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
