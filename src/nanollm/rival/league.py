"""Resumable two-player optimization with independently replayable mechanics."""

from __future__ import annotations

import fcntl
import gzip
import json
import math
import os
import platform
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from atompile.fetch import digest
from nanollm.gears import tournament
from nanollm.gears.mount_report import compare_lock

from . import features as ft
from . import game as g
from . import policy as p

HERE = Path(__file__).parent
FILES = ("game.py", "league.py", "features.py", "policy.py")
MECHANICS = ("joint.py", "joint_trials.py", "mount_report.py", "turn_live.py", "contact_checked.c")
GEARS = HERE.parent / "gears"


def sources():
    paths = [*(HERE / name for name in FILES), *(GEARS / name for name in MECHANICS)]
    return {f.name: digest(f) for f in paths}


def identity():
    return dict(
        protocol=g.PIN,
        source=sources(),
        mechanics=tournament.version(g.PIN),
        machine=platform.machine(),
        system=platform.system(),
        torch=str(torch.__version__),
        python=platform.python_version(),
    )


def consistent(record):
    """Check portable inputs separately from compiler, host and runtime versions."""
    if (
        record["protocol"] != g.PIN
        or record["source"] != sources()
        or record["mechanics"]["plan"] != g.PIN
    ):
        raise ValueError("Different protocol or implementation")
    hashes = record["mechanics"]["source"]
    expected = tournament.version(g.PIN)["source"]
    if set(hashes) != set(expected) or any(
        hashes[k] != v for k, v in expected.items() if not k.endswith(".so")
    ):
        raise ValueError("Changed simulation source")


def ensure(path, report, *, verify):
    if verify and not path.is_file():
        raise ValueError(f"No saved record at {path}")
    tournament.save(path, report)


def store(path, record):
    if path.exists():
        if restore(path) != record:
            raise ValueError(f"Round changed at {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{os.getpid()}.partial")
    msg = dict(sha256=tournament.fingerprint(record), data=record)
    temp.write_bytes(
        gzip.compress(
            json.dumps(msg, allow_nan=False, separators=(",", ":")).encode(),
            compresslevel=5,
            mtime=0,
        )
    )
    temp.replace(path)


def restore(path):
    raw = json.loads(gzip.decompress(path.read_bytes()))
    if raw["sha256"] != tournament.fingerprint(raw["data"]):
        raise ValueError("Round checksum mismatch")
    return raw["data"]


def weights(modules):
    return {
        label + "." + key: w.detach().numpy().copy()
        for label, m in modules.items()
        if m is not None
        for key, w in m.state_dict().items()
    }


def save_checkpoint(path, agents, *, verify):
    data = weights(agents)
    if not data:
        return None
    if path.is_file():
        with np.load(path, allow_pickle=False) as raw:
            if set(raw.files) != set(data) or any(
                not np.array_equal(raw[k], v) for k, v in data.items()
            ):
                raise ValueError("Model does not match replay")
    else:
        if verify:
            raise ValueError("Missing model checkpoint")
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(f".{os.getpid()}.partial")
        with tmp.open("xb") as f:
            np.savez(f, **data)
        tmp.replace(path)
    return digest(path)


def load_checkpoint(path, agents, *, close=False):
    expected = weights(agents)
    with np.load(path, allow_pickle=False) as raw:
        if set(raw.files) != set(expected):
            raise ValueError("Unexpected model keys")
        for name, model in agents.items():
            if model is None:
                continue
            restored = {}
            for k in model.state_dict():
                key = name + "." + k
                x, y = raw[key], expected[key]
                if (
                    x.shape != y.shape
                    or x.dtype != y.dtype
                    or not np.isfinite(x).all()
                    or close
                    and not np.allclose(x, y, rtol=1e-7, atol=1e-8)
                ):
                    raise ValueError(f"Invalid or different model parameter {key}")
                restored[k] = torch.from_numpy(x)
            model.load_state_dict(restored, strict=True)


def candidates(offers, items, ids, probs):
    return dict(
        offers=tournament.fingerprint([[s.vector for s in group] for group in offers]),
        sampled=ids.flatten().tolist(),
        selected=[s.vector for s in items],
        probabilities=probs.detach().tolist(),
    )


def play(threads, step, seed, agents, parents, mode, *, old=None):
    actor, anchor, tester, opt_actor, opt_tester = agents
    offers = g.offered(seed, step)
    challenges, ids, probs = p.choose(tester, parents, offers, seed, step)
    first = candidates(offers, challenges, ids, probs)
    n = mode["children"]

    def outcomes(builds, stresses, name):
        if old is None:
            return g.matches(threads, builds, stresses, mode)
        compare_lock(old["challenge"], first)
        saved = old[name]
        return [g.check(b, s, mode, z) for b, s, z in zip(builds, stresses, saved, strict=True)]

    groups = outcomes(parents, challenges, "opening")
    view = p.observe(parents, challenges, groups)
    move = p.propose(actor, anchor, parents, view, seed, step)
    builds = [z for lane in move.children for z in lane]
    exposures = [s for s in challenges for _ in range(n)]
    if old is not None and old["children"] != [b.program for b in builds]:
        raise ValueError("Actions changed during replay")
    measured = outcomes(builds, exposures, "replies")
    answers = np.array([g.grade(r, training=True) for r in measured]).reshape(len(parents), n)
    rewards = p.tensor(answers)
    utilities = np.column_stack(([g.grade(r, training=True) for r in groups], answers))
    winners = utilities.argmax(1).tolist()
    promoted = [[a, *b][i] for a, b, i in zip(parents, move.children, winners, strict=True)]

    record = dict(
        round=step,
        parents=[b.program for b in parents],
        challenge=first,
        opening=groups,
        tokens=move.ids.tolist(),
        children=[b.program for b in builds],
        replies=measured,
        logp=move.logprobs().detach().tolist(),
        values=utilities.tolist(),
        winners=winners,
        next_parents=[b.program for b in promoted],
    )
    if opt_actor is not None:
        record["actor"] = p.learn_actor(move, rewards, actor, opt_actor)
    if opt_tester is not None:
        record["tester"] = p.learn_tester(ids, probs, rewards, tester, opt_tester)
    if old is not None:
        compare_lock(old, record)
    return promoted, record


def round_counts(record):
    rows = [r for field in ("opening", "replies") for group in record[field] for r in group]
    return dict(
        launches=len(rows),
        steps=sum(r["steps"] for r in rows),
        passes=sum(r["admissible"] for r in rows),
        replacements=sum(i > 0 for i in record["winners"]),
    )


def locations(root, seed, arm):
    return root / str(seed) / "supervised", root / str(seed) / arm


def teach(folder, seed, source, data, *, verify):
    with lock(folder, verify=verify):
        actor, tester = p.initialize(seed)
        losses = p.supervise(actor, data, seed)
        pin = save_checkpoint(folder / "start.npz", dict(actor=actor, tester=tester), verify=verify)
        receipt = dict(seed=seed, run=source, losses=losses, sha256=pin)
        ensure(folder / "report.json", receipt, verify=verify)


def setup(root, seed, arm, source):
    folder, _ = locations(root, seed, arm)
    actor, tester = p.initialize(seed)
    pin = None
    if arm != "local":
        receipt = json.loads((folder / "report.json").read_bytes())
        pin = digest(folder / "start.npz")
        if receipt["seed"] != seed or receipt["sha256"] != pin or receipt["run"] != source:
            raise ValueError("Inconsistent initialization")
        load_checkpoint(folder / "start.npz", dict(actor=actor, tester=tester))
    return pin, p.learner(actor, tester, arm)


@contextmanager
def lock(folder, *, verify):
    if not verify:
        folder.mkdir(exist_ok=True, parents=True)
    # Lock a directory descriptor. A read-only verifier leaves no hidden files.
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, (fcntl.LOCK_SH if verify else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def start(root, seed, arm, source, pool, *, verify=False, portable=False, reserve=0, limit=None):
    cfg = g.settings()["training"]
    if (
        arm not in cfg["arms"]
        or seed not in cfg["seeds"]
        or portable
        and not verify
        or not math.isfinite(reserve)
        or reserve < 0
        or limit is not None
        and limit not in range(1, cfg["rounds"] + 1)
    ):
        raise ValueError("Invalid training job")
    _, folder = locations(root, seed, arm)
    with lock(folder, verify=verify):
        if portable:
            source = json.loads((folder / "run.json").read_bytes())["run"]
            consistent(source)
        pin, agents = setup(root, seed, arm, source)
        spec = dict(seed=seed, arm=arm, run=source, initial=pin)
        ensure(folder / "run.json", spec, verify=verify)
        parents = g.openings()
        chain = tournament.fingerprint(spec)
        counts = []
        for i in range(limit or cfg["rounds"]):
            key = folder / f"round-{i:03}.json.gz"
            if key.is_file():
                saved = restore(key)
                if saved["previous"] != chain:
                    raise ValueError("Unrelated rounds")
                parents, current = play(None, i, seed, agents, parents, cfg, old=saved["round"])
                if not portable and current != saved["round"]:
                    raise ValueError("Numerical drift on the same training host")
            else:
                if verify:
                    raise ValueError("Missing training round")
                if shutil.disk_usage(folder).free < reserve * 10**9 + 40_000_000:
                    raise ValueError("Training would violate disk reserve")
                t0 = time.monotonic()
                parents, current = play(pool, i, seed, agents, parents, cfg)
                saved = dict(previous=chain, round=current, elapsed=time.monotonic() - t0)
                store(key, saved)
                print(
                    seed, arm, i + 1, round_counts(current), round(saved["elapsed"], 2), flush=True
                )
            counts.append(round_counts(current))
            chain = tournament.fingerprint(saved)
        if len(counts) < cfg["rounds"]:
            return None

        checkpoint = folder / "final.npz"
        models = dict(actor=agents[0], tester=agents[2])
        if portable and arm != "local":
            load_checkpoint(checkpoint, models, close=True)
            sha = digest(checkpoint)
        else:
            sha = save_checkpoint(checkpoint, models, verify=verify)
        summary = dict(
            seed=seed,
            arm=arm,
            initial=pin,
            sha256=sha,
            rounds=len(counts),
            designs=[b.program for b in parents],
            chain=chain,
            totals={k: sum(row[k] for row in counts) for k in counts[0]},
        )
        ensure(folder / "report.json", summary, verify=verify)
        print(seed, arm, "checked", chain, summary["totals"], flush=True)
        return summary


def train(root, seeds, arms, workers, *, verify=False, portable=False, reserve=0, limit=None):
    source = identity()
    if not 1 <= workers <= 32 or portable and not verify:
        raise ValueError("Invalid worker or verification settings")
    g.openings()
    if not portable and set(arms) != {"local"}:
        data = ft.training()
        for seed in seeds:
            folder, _ = locations(root, seed, "direct")
            teach(folder, seed, source, data, verify=verify)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for arm in arms:
            for seed in seeds:
                start(
                    root,
                    seed,
                    arm,
                    source,
                    pool,
                    verify=verify,
                    portable=portable,
                    reserve=reserve,
                    limit=limit,
                )
