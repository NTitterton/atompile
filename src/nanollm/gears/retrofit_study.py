"""Blind controls and qualified trials using the same ordered installation requests."""

from __future__ import annotations

import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import arena, moving_arena
from nanollm.synthesis import questions

from . import carve, moving, retrofit, transfer

VERSION = "retrofit-v1"
ANCHORS = ("self_play", "screen_75")


def identity(obj):
    content = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def uniform(cfg, row, anchor, menus):
    count = cfg["budget"]
    rng = random.Random(f"{cfg['seed']}/{anchor}/{row['id']}/uniform")
    a, b = menus
    return [[a[k // len(b)], b[k % len(b)]] for k in rng.sample(range(len(a) * len(b)), count)]


def derangement(cfg, rows, anchor):
    """One seeded cyclic reassignment per gear pair. No request sees its own id."""
    permutation = {}
    for pair in sorted({r["brief"]["mesh"] for r in rows}):
        selected = [i for i, row in enumerate(rows) if row["brief"]["mesh"] == pair]
        if len(selected) < 2:
            raise ValueError("Reassignment needs more than one observation per pair")
        rng = random.Random(f"{cfg['seed']}/{anchor}/{pair}/permutation")
        rng.shuffle(selected)
        k = rng.randrange(1, len(selected))
        permutation.update(zip(selected, selected[k:] + selected[:k], strict=True))
    return [int(permutation[i]) for i in range(len(rows))]


def prepare(cfg, base, sha):
    rows = base["requests"]
    if (
        cfg["version"] != VERSION
        or tuple(cfg["anchors"]) != ANCHORS
        or cfg["short"] != dict(pitches=moving.PITCHES, dt=moving.DT, cases=36)
        or cfg["budget"] != 8
        or len(rows) != 72
        or len({r["id"] for r in rows}) != len(rows)
        or set(r["brief"]["mesh"] for r in rows) != set(retrofit.MESHES)
    ):
        raise ValueError("Unexpected retrofit protocol")
    menus = {pair: list(map(list, retrofit.choices(pair))) for pair in retrofit.MESHES}
    if len({tuple(d) for pair in retrofit.MESHES[:2] for d in menus[pair]}) != 1:
        raise ValueError("Unexpected change in S8, S16 or H16 cuts")
    arms = {}
    for anchor in ANCHORS:
        perm = derangement(cfg, rows, anchor)
        arms[anchor] = [
            dict(
                id=r["id"],
                move=r["selected"][anchor]["move"],
                shuffled=perm[i],
                uniform=uniform(cfg, r, anchor, menus[r["brief"]["mesh"]]),
            )
            for i, r in enumerate(rows)
        ]
    return dict(
        config=cfg,
        plan=sha,
        menus=menus,
        arms=arms,
        protocol={
            module.__name__: digest(Path(module.__file__))
            for module in (retrofit, moving, carve, arena, moving_arena, questions)
        },
    )


def write_once(path, data, *, create=True):
    if create and not path.exists():
        atomic_json(path, data)
    if transfer.read(path) != data:
        raise ValueError(f"Existing record differs at {path.name}")
    return digest(path)


def keyname(key):
    i, action, cut = key
    return f"{i:03d}-{action}-{cut[0]:02d}-{cut[1]:02d}"


def inputs(recipe, raw=None, *, stock=False):
    """Distinct simulations, independent of enumeration order or relative run speed."""
    tasks = set()
    for a in ANCHORS:
        for i, row in enumerate(recipe["arms"][a]):
            key = i, row["move"]
            tasks.add((*key, retrofit.STOCK))
            if stock:
                continue
            options = list(row["uniform"])
            if raw is not None:
                options.extend(raw[a][i])
                options.extend(raw[a][row["shuffled"]])
            for cut in options:
                tasks.add((*key, tuple(cut)))
    return sorted(tasks)


def measure(root, plan, sha, tasks, *, short, workers=0):
    """Validate before accepting an earlier run, including on resume."""
    folder = root / ("short" if short else "long")
    if workers:
        folder.mkdir(parents=True, exist_ok=True)
    current = transfer.compiled() if workers else None
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Missing or repeated trials")

    def one(key):
        i, action, cuts = key
        path = folder / (keyname(key) + ".json")
        row = plan["requests"][i]
        point = dict(study=sha, id=row["id"], move=action, cuts=list(cuts), short=short)
        if workers and not path.exists():
            result = retrofit.simulate(plan, row, action, cuts, short)
            atomic_json(path, dict(query=point, build=current, cases=result))
        value = transfer.read(path)
        if value["query"] != point or (current and value["build"] != current):
            raise ValueError("Inconsistent simulator or request")
        data = retrofit.simulate(plan, row, action, cuts, short, existing=value["cases"])
        if cuts == retrofit.STOCK and short:
            for anchor in ANCHORS:
                if row["selected"][anchor]["move"] == action:
                    retrofit.verify_stock(row, anchor, data)
        return data, value["build"], digest(path)

    if workers:
        # Consume completed results continuously to bound peak memory.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for j, _ in enumerate(pool.map(one, tasks), 1):
                if j == 1 or j % 10 == 0 or j == len(tasks):
                    print(folder.name, j, "of", len(tasks), flush=True)
        return None
    data, hashes, build = {}, {}, None
    for key in tasks:
        rows, host, sha256 = one(key)
        if build is not None and host != build:
            raise ValueError("A matched study must use one simulator build")
        build = host
        data[key] = rows
        hashes[keyname(key)] = sha256
    return data, dict(
        build=build,
        configurations=len(tasks),
        sha256=identity(hashes),
        simulations=sum(len(y) for y in data.values()),
        steps=sum(m["steps"] for y in data.values() for m in y.values()),
    )


def check_plan(parent, root, config, sha, *, create=False):
    base = transfer.read_plan(parent, transfer.read(Path("configs/transfer.json")), sha)
    recipe = prepare(transfer.read(config), base, sha)
    key = write_once(root / "study.json", recipe, create=create)
    return base, recipe, key
