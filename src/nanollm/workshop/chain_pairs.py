"""Select reversible chain exchanges without solving any child load case."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import open_exchange as api
from atompile.fetch import digest

from . import sector_inputs as q

c, p = q.c, q.p
SPEC = Path("configs/open-exchange.json")
PLAN = Path("reports/exchange-parents.json")
INVENTORY = Path("reports/exchange-parents.json.gz")
RANKED = Path("reports/ranking-menus.json.gz")
LIMIT = 39_000_000
BUDGET = q.archive.runs.budget
REASONS = {v: k for k, v in api.RESULTS.items()}


@lru_cache(maxsize=1)
def settings():
    if digest(SPEC) != api.SPEC:
        raise ValueError("Unexpected exchange protocol")
    d = json.loads(SPEC.read_bytes())
    if (
        d["seed"] != api.SEED
        or d["queries"] != api.MAX_CHAINS + 1
        or any(digest(Path(k)) != v for k, v in d["sources"].items())
        or d["fit"] != json.loads(Path("configs/shims.json").read_bytes())["fit"]
    ):
        raise ValueError("Unexpected source or settings")
    return d


def originals():
    all_rows = q.load_menus(settings()["sources"][str(q.PLAN)])
    if any(len(all_rows[k]) != settings()["population"][k] for k in q.PARTS):
        raise ValueError("Unexpected original inventory")
    return all_rows


def sources():
    names = [Path(m.__file__) for m in (api, q, p, c, p.spring, p.caps, c.carve)]
    return {path.name: digest(path) for path in [*names, Path(__file__)]}


@dataclass(frozen=True)
class Screen:
    drawings: set
    train: set
    earlier: set

    def block(self, m, ids):
        edge = q.pair_key(m)
        if edge in self.train:
            return "T", None
        if edge in self.earlier:
            return "E", None
        new = m.indices(ids)
        if c.stamp(new) in self.drawings:
            return "D", None
        return "+", new


def packed(parent, accepted, flags, margins):
    """Only the locations of usable endpoints appear in the prompt."""
    key = parent["carbon_sha256"]
    needed = {(-1, m.remove) for m in accepted} | {(1, m.fill) for m in accepted}
    rows = sorted(needed, key=lambda e: api.order(key, *e))
    chains = []
    index = {}
    for sign, path in rows:
        change = (margins.gain if sign > 0 else margins.loss)[path]
        ppm = round(change * (1e6 / margins.score))
        index[sign, path] = len(chains)
        chains.append([sign, list(path), *q.locations(path), ppm])
    pairs = [[index[-1, m.remove], index[1, m.fill]] for m in accepted]
    row = dict(id=parent["id"], parent=key, chains=chains, pairs=pairs, screen="".join(flags))
    api.check(row)
    return row


def screen(parent, rules, reverse=False):
    driver, body = c.stock()
    ids = np.asarray(parent["body_carbons"])
    original = body.build(ids).part
    counts = tuple(parent["counts"])
    mass = parent["pair_mDa"] - c.mass(driver.atoms)
    if (
        c.stamp(ids) != parent["carbon_sha256"]
        or p.composition(original) != counts
        or c.mass(original.atoms) != mass
    ):
        raise ValueError("Changed parent geometry")
    moves = p.choices(ids)
    if len(moves) != parent["available"]:
        raise ValueError("Different set of potential exchanges")
    flags = []
    accepted = []
    for m in reversed(moves) if reverse else moves:
        status, new = rules.block(m, ids)
        if new is not None:
            try:
                part = body.build(new).part
            except c.Rejected as err:
                status = REASONS[str(err)]
            else:
                if p.composition(part) != counts or c.mass(part.atoms) != mass:
                    raise ValueError("Changed composition or mass")
                back = m.reversed()
                if back not in p.choices(new):
                    status = "I"
                elif not np.array_equal(back.indices(new), ids):
                    raise ValueError("Inexact reversal")
                else:
                    accepted.append(m)
        flags.append(status)
    if reverse:
        flags.reverse()
        accepted.reverse()
    margins = None
    if accepted:
        margins = p.estimate(ids, accepted)
        if not math.isclose(parent["spring_A2"], margins.score, rel_tol=2e-10, abs_tol=0.0):
            raise ValueError("Changed whole-rim estimate")
    return packed(parent, accepted, flags, margins)


def moves(row):
    return [p.Exchange(*api.exchange(row, i)) for i in range(len(row["pairs"]))]


def inspect(parent, row, rules):
    summary = api.check(row)
    ids = np.asarray(parent["body_carbons"])
    pairs = p.choices(ids)
    if (
        parent["carbon_sha256"] != row["parent"]
        or parent["id"] != row["id"]
        or len(pairs) != len(row["screen"])
        or parent["available"] != len(pairs)
    ):
        raise ValueError("Mismatched parent or screen")
    legal = moves(row)
    if legal != [m for m, status in zip(pairs, row["screen"], strict=True) if status == "+"]:
        raise ValueError("Changed legal pair")
    if any(ch[2:5] != q.locations(tuple(ch[1])) for ch in row["chains"]):
        raise ValueError("Wrong endpoint location")
    children = []
    for m, status in zip(pairs, row["screen"], strict=True):
        expect, new = rules.block(m, ids)
        if (expect != "+" or status in "TED") and expect != status:
            raise ValueError("Changed historical exclusion")
        if status == "+":
            children.append(c.stamp(new))
    if len(set(children)) != len(children):
        raise ValueError("Repeated drawing on one parent")
    return summary, pairs, legal, children


def starting(old):
    return Screen({r["carbon_sha256"] for r in old["test"]}, set(), set())


def held_out(old, training_children, potential):
    previous = q.read(RANKED)
    drawings, _ = q.used(old["train"] + old["test"] + previous)
    _, edits = q.used(old["test"] + previous)
    drawings.update(r["carbon_sha256"] for r in old["train"])
    return Screen(training_children | drawings, potential, edits)


def stats(parents, rows, rules):
    counts = Counter()
    by_group = Counter()
    children = set()
    used = set()
    potential = set()
    chain_lengths = Counter()
    outcomes = hashlib.sha256()
    empty = []
    for source, row in zip(parents, rows, strict=True):
        tally, all_moves, allowed, shapes = inspect(source, row, rules)
        counts.update(tally)
        potential.update(map(q.pair_key, all_moves))
        used.update(map(q.pair_key, allowed))
        children.update(shapes)
        outcomes.update(c.encode([source["id"], shapes]))
        if allowed:
            by_group[source["branch"] + "." + str(source["seed"])] += 1
        else:
            empty.append(source["id"])
        chain_lengths.update(map(str, (len(m.fill) for m in allowed)))

    def spread(nums):
        v = sorted(nums)
        n = len(v)
        return dict(min=v[0], median=(v[n // 2] + v[(n - 1) // 2]) / 2, max=v[-1], total=sum(v))

    edges = spread([len(r["pairs"]) for r in rows])
    if edges["total"] != counts["legal"] or not edges["total"]:
        raise ValueError("Bad legal action total")
    summary = dict(
        parents=len(rows),
        skipped=empty,
        groups=dict(sorted(by_group.items())),
        results=dict(sorted(counts.items())),
        legs=spread([len(r["chains"]) for r in rows]),
        moves=edges,
        by_length=dict(sorted(chain_lengths.items())),
        distinct_candidates=len(potential),
        distinct_exchanges=len(used),
        distinct_children=len(children),
        repeated_exchanges=counts["legal"] - len(used),
        repeated_children=counts["legal"] - len(children),
        child_sha256=outcomes.hexdigest(),
    )
    return summary, children, potential


def cache_path(root, stage, part, key):
    if (
        stage not in ("record", "repeat")
        or part not in q.PARTS
        or len(key) != 64
        or any(s not in "abcdef0123456789" for s in key)
    ):
        raise ValueError("Unexpected row name")
    return root / stage / part / (key + ".json")


def read_item(dest, signature):
    if dest.is_symlink() or dest.stat().st_size > 200_000:
        raise ValueError("Unsafe intermediate")
    data = dest.read_bytes()
    row = json.loads(data)
    if (
        data != c.encode(row)
        or set(row) != {"signature", "key", "row"}
        or row["signature"] != signature
        or q.fingerprint(row["row"]) != row["key"]
    ):
        raise ValueError("Stale or damaged intermediate")
    return row["row"]


def atomic(dest, data):
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        try:
            out.write(data)
            out.flush()
            os.link(out.name, dest)
        finally:
            Path(out.name).unlink(missing_ok=True)


def init(rules, sig, reserve):
    global POLICY, SOURCE, RESERVE
    POLICY, SOURCE, RESERVE = rules, sig, reserve


def worker(parent, dest, reverse):
    if not (dest.exists() or dest.is_symlink()):
        row = screen(parent, POLICY, reverse)
        BUDGET(dest.parent, RESERVE, 1_000_000)
        atomic(dest, c.encode(dict(signature=SOURCE, key=q.fingerprint(row), row=row)))
    return read_item(dest, SOURCE)


def generate(parents, rules, root, mode, part, signature, reserve, workers):
    tasks = {}
    completed = {}
    dest = root / mode / part
    dest.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.resolve() != root.resolve() / mode / part:
        raise ValueError("Unexpected cache directory")
    BUDGET(dest, reserve, 100_000_000)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=init,
        initargs=(rules, signature, reserve),
    ) as pool:
        for parent in sorted(parents, key=lambda r: -r["available"]):
            target = cache_path(root, mode, part, parent["carbon_sha256"])
            job = pool.submit(worker, parent, target, mode == "repeat")
            tasks[job] = parent["id"]
        for future in as_completed(tasks):
            row = future.result()
            if row["id"] != tasks[future]:
                raise ValueError("Wrong cached row")
            completed[row["id"]] = row
            if len(completed) % 16 == 0 or len(completed) == len(parents):
                print(mode, part, len(completed), "of", len(parents), flush=True)
    return [completed[r["id"]] for r in parents]


def run(root, mode, workers, reserve, output_reserve):
    previous = originals()
    signature = q.fingerprint([api.SPEC, sources()])
    rules = starting(previous)
    if mode not in ("record", "repeat", "check"):
        raise ValueError("Invalid inventory action")
    if mode == "record":
        for path in (INVENTORY, PLAN):
            if path.exists() or path.is_symlink():
                raise ValueError("Keep the original inventory")
            BUDGET(path.parent, output_reserve, LIMIT + 1_000_000)
        data = {}
    else:
        data = q.read(INVENTORY, limit=LIMIT)
        if set(data) != set(q.PARTS):
            raise ValueError("Missing part")
    results = {}
    for part in q.PARTS:
        parents = previous[part]
        if mode != "check":
            rows = generate(parents, rules, root, mode, part, signature, reserve, workers)
            if mode == "repeat" and c.encode(rows) != c.encode(data[part]):
                raise ValueError("Changed inventory on repeat")
            data[part] = rows
        results[part], children, potential = stats(parents, data[part], rules)
        print("accounted", part, results[part]["moves"], flush=True)
        if part == "train":
            rules = held_out(previous, children, potential)
    raw = c.encode(data)
    if len(raw) > LIMIT:
        raise ValueError("Exceeded output bound")
    report = dict(
        version="exchange-parents-1",
        protocol=api.SPEC,
        sources=sources(),
        sha256=q.fingerprint(data),
        uncompressed=len(raw),
        codes=api.RESULTS,
        summary=results,
    )
    if mode == "record":
        body = gzip.compress(raw, compresslevel=6, mtime=0)
        if len(body) > LIMIT:
            raise ValueError("Oversized gzip file")
        atomic(INVENTORY, body)
        atomic(PLAN, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    elif c.encode(report) != c.encode(json.loads(PLAN.read_bytes())):
        raise ValueError("Inventory mismatch")
    print(digest(PLAN))


def read(pin):
    if digest(PLAN) != pin:
        raise ValueError("Wrong inventory digest")
    plan = json.loads(PLAN.read_bytes())
    data = q.read(INVENTORY, limit=LIMIT)
    if plan["protocol"] != api.SPEC or plan["sha256"] != q.fingerprint(data):
        raise ValueError("Different inventories")
    old = originals()
    result = {}
    for part in q.PARTS:
        joined = []
        for src, row in zip(old[part], data[part], strict=True):
            if row["id"] != src["id"] or row["parent"] != src["carbon_sha256"]:
                raise ValueError("Drawing identity mismatch")
            if row["pairs"]:
                joined.append((src, row))
        result[part] = joined
    return result
