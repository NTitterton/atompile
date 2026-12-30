"""Independent checks on the fresh inventory and margin-limited GPT policy."""

from __future__ import annotations

import hashlib
import math
import struct
from collections import Counter

import numpy as np

from . import single_chains as game

t = game.a
RULES = "258d997f2083afd64574a3e2144ffe7f002c43b063243034d8f4bf2a3be50228"
FAMILIES = ("spiral", "vault", "fork")
SEEDS = (2731503, 2731504, 2731505)
AMP = 0.25
SCALE = 4
PER = 32
POOL = 64
BATCH = 96
MOVES = 20


def policy(panel, adapted, frozen):
    if len(adapted) != len(panel.labels):
        raise ValueError("Expected one contrast per endpoint")
    return panel.fixed() + AMP * np.tanh(game.centered(adapted, frozen) / SCALE)


def stamp(deleted):
    if (
        not isinstance(deleted, list)
        or len(deleted) < 300
        or any(type(i) is not int or not 0 <= i < 65536 for i in deleted)
        or sorted(set(deleted)) != deleted
    ):
        raise ValueError("Wrong interior sites")
    return hashlib.sha256(struct.pack(f"<{len(deleted)}q", *deleted)).hexdigest()


def ticket(rules, parent, action):
    return t.fingerprint([rules["order_seed"], parent, *action])


def shortlist(tried, *, rejected=False):
    """The ledger arrives in hash order. Net ties use physical order."""
    enough = sum(s == "+" for _, s, _ in tried) >= MOVES
    if (
        len(tried) > BATCH
        or any(
            type(i) is not int
            or i < 0
            or status not in t.RESULTS
            or (
                type(net) is not int
                if status == "+" and enough and not rejected
                else net is not None
            )
            for i, status, net in tried
        )
        or len({i for i, _, _ in tried}) != len(tried)
    ):
        raise ValueError("Broken eligibility ledger")
    scores = {i: v for i, s, v in tried if s == "+"}
    if rejected and len(scores) < MOVES:
        raise ValueError("No eligibility test for too few legal moves")
    if rejected or len(scores) < MOVES:
        return []
    first = sorted(scores, key=lambda i: (-scores[i], i))[:10]
    rest = [i for i in scores if i not in first][:10]
    return sorted(first + rest)


def reuse(rows):
    pairs = Counter(
        tuple(sorted(t.exchange(row, i))) for row in rows for i in range(len(row["pairs"]))
    )
    return dict(
        unique=len(pairs),
        repeated=sum(v > 1 for v in pairs.values()),
        max_uses=max(pairs.values(), default=0),
        extra=sum(pairs.values()) - len(pairs),
    )


def geometry(row):
    """Keep the exact graph. The solver needs no parent estimates."""
    chains = []
    for item in row["chains"]:
        if len(item) != 6 or type(item[-1]) is not int or not 0 <= item[-1] < 2**50:
            raise ValueError("Invalid endpoint estimate")
        chains.append([*item[:-1], 0])
    shape = dict(row, chains=chains)
    t.check(shape)
    return shape


def marker(chain):
    tag = game.prompt.encode_chain([*chain[:-1], 0])
    value = chain[-1]
    if type(value) is not int or not 0 <= value < 2**50:
        raise ValueError("Invalid endpoint estimate")
    level = min(999, round(32 * math.log2(1 + value)))
    return f"{tag[:-4]}{level:03d}?"


def large(rows):
    endpoints = [ch for r in rows for ch in r["chains"]]
    return dict(
        over=[r["id"] for r in rows if any(c[-1] > 1_000_000_000 for c in r["chains"])],
        endpoints=sum(ch[-1] > 1_000_000_000 for ch in endpoints),
        saturated=sum(marker(ch).endswith("999?") for ch in endpoints),
        largest_ppm=max(ch[-1] for ch in endpoints),
    )


def catalog(rows, *, order="original"):
    if (
        not rows
        or len(rows) > 996
        or order not in ("original", "reverse", "interleave")
        or len(set(r["id"] for r in rows)) != len(rows)
    ):
        raise ValueError("Expected distinct gears in a known order")
    listed = []
    labels = set()
    for row in rows:
        geometry(row)
        chain = [marker(ch) for ch in row["chains"]]
        if order == "reverse":
            chain.reverse()
        if order == "interleave":
            chain = chain[1::2] + chain[::2]
        listed.append(chain)
        labels.update(chain)
    names = tuple(sorted(labels))
    lookup = {tag: j for j, tag in enumerate(names)}
    index = np.full((len(rows), game.WIDTH), -1, dtype=np.int64)
    for i, seq in enumerate(listed):
        index[i, : len(seq)] = [lookup[v] for v in seq]
    index.flags.writeable = False
    return game.Catalog(names, index)


def inspect(rules, data):
    """Recompute eligibility, the deterministic subsample and all physical child IDs."""
    if data["rules"] != RULES or len(data["pools"]) != POOL * 3 or len(data["history"]) != 3:
        raise ValueError("Incomplete selection")
    blocked = data["excluded_mDa"]
    if (
        blocked != sorted(set(blocked))
        or not blocked
        or any(type(x) is not int or x <= 0 for x in blocked)
    ):
        raise ValueError("Missing excluded masses")
    seen = set(blocked)
    children = set()
    rows = []
    parents = []
    info = {}
    for index, family in enumerate(FAMILIES):
        attempts = data["history"][index]
        sources = data["pools"][index * POOL : (index + 1) * POOL]
        origin = rules["starts"][index]
        if (
            not 0 < len(attempts) <= rules["attempts"]
            or attempts[-1] != "kept"
            or [origin + i for i, v in enumerate(attempts) if v == "kept"]
            != [w["parent"]["seed"] for w in sources]
        ):
            raise ValueError("Changed order in generator")
        good = []
        for k, w in enumerate(sources):
            parent = w["parent"]
            mass = parent["pair_mDa"]
            ids = parent["body_carbons"]
            count = parent["available"]
            if (
                parent["id"] != f"{family}.{k:03d}"
                or parent["family"] != family
                or type(mass) is not int
                or mass <= 0
                or mass in seen
                or stamp(ids) != parent["carbon_sha256"]
                or not MOVES <= count <= rules["hard_limit"]
                or not 0 <= w["eligible"] <= count
                or any(type(n) is not int or n <= 0 for n in parent["counts"])
                or len(parent["counts"]) != 3
            ):
                raise ValueError("Changed parent or overlapping mass")
            seen.add(mass)
            tried = w["tried"]
            issue = w.get("rejected")
            if "rejected" in w and (
                not issue
                or issue[0] not in ("whole", "sector")
                or len(issue) != 2
                or issue[1] not in rules["revision"][issue[0]]
            ):
                raise ValueError("Unknown starting solve failure")
            selected = shortlist(tried, rejected=bool(issue))
            if (
                len(tried) != min(BATCH, w["eligible"])
                or any(i >= count for i, _, _ in tried)
                or selected != w["selected"]
            ):
                raise ValueError("Changed shortlist")
            if not selected:
                if w["row"] is not None or w["children"]:
                    raise ValueError("Unexpected proposal")
                continue
            good.append(w)
            row = w["row"]
            geometry(row)
            if (
                row["id"] != parent["id"]
                or row["parent"] != parent["carbon_sha256"]
                or row["screen"] != "+" * MOVES
                or len(w["children"]) != MOVES
                or not math.isfinite(parent["spring_A2"])
                or parent["spring_A2"] <= 0
            ):
                raise ValueError("Wrong physical menu")
            order = [i for i, _, _ in tried if i in selected]
            if order != sorted(
                selected,
                key=lambda i: ticket(rules, row["parent"], t.exchange(row, selected.index(i))),
            ):
                raise ValueError("Unexpected ticket order")
            values = {i: v for i, _, v in tried}
            for j, (a, b) in enumerate(row["pairs"]):
                value = row["chains"][b][-1] - row["chains"][a][-1]
                child = stamp(t.edit(row, j, ids))
                if (
                    value != values[selected[j]]
                    or child != w["children"][j]
                    or child in children
                    or child == parent["carbon_sha256"]
                ):
                    raise ValueError("Different child or score estimate")
                children.add(child)
        if len(good) < PER:
            raise ValueError(f"Insufficient eligible {family} drawings")
        batch = good[:PER]
        rows.extend(w["row"] for w in batch)
        parents.extend(w["parent"] for w in batch)
        declined = Counter(" ".join(w["rejected"]) for w in sources if "rejected" in w)
        status = Counter(t.RESULTS[s] for w in sources for _, s, _ in w["tried"])
        info[family] = dict(
            attempts=len(attempts),
            reasons=dict(Counter(attempts)),
            available=sum(w["parent"]["available"] for w in sources),
            unseen=sum(w["eligible"] for w in sources),
            rebuilds=dict(status),
            qualified=len(good),
            baseline_refusals=dict(declined),
            chosen=[w["parent"]["id"] for w in batch],
            mass_mDa=[
                min(w["parent"]["pair_mDa"] for w in batch),
                max(w["parent"]["pair_mDa"] for w in batch),
            ],
            reused=reuse([w["row"] for w in batch]),
        )
    panel = catalog(rows)
    return (
        parents,
        rows,
        dict(
            families=info,
            panel=list(panel.stats(rows)),
            reuse=reuse(rows),
            range_check=large(rows),
            excluded_masses=len(blocked),
            menus=t.fingerprint(rows),
            parents=t.fingerprint(parents),
            children=t.fingerprint(sorted(children)),
        ),
    )
