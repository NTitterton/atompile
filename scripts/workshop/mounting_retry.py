"""Check a fixed two-attempt strategy under independent changes in step and duration.

Use Shims games/train and games/resolution plus Mounting Repeats games/train.
The disjoint fit uses no repeat measurements. Re-evaluate the frozen decision,
including an unchanged initial mounting when the two observed scores tie.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile import guide, tables
from atompile import mounting_labels as labels
from atompile import shim_game as game
from atompile import shim_results as pairs
from atompile.fetch import digest
from atompile.snapshot import Snapshot

REPEATS = "mounting-repeats"
INPUTS = {"shims": pairs.RESOLUTION, REPEATS: (("games", "train"),)}
SUBSET = range(4, 132)


def choose_pair(rows):
    """Choose the best single letter, then the best addition to it. Ties in letter order."""
    if not rows or any(row["stage"] != "train" for row in rows):
        raise ValueError("Fit only on original training games")
    scores = np.stack([game.matrix(row).mean(1) for row in rows])
    best = scores.sum(0)
    i = int(best.argmax())
    both = np.maximum(scores[:, i : i + 1], scores).sum(0)
    j = max([k for k in range(6) if k != i], key=both.__getitem__)
    return dict(
        games=len(rows),
        first=game.CODES[i],
        retry=game.CODES[j],
        score=(best / len(rows)).tolist(),
        with_retry=(both / len(rows)).tolist(),
    )


def decide(rows, rule):
    """Observe the second outcome only when the first fails and the mounts differ."""
    i, j = (game.CODES.index(rule[k]) for k in ("first", "retry"))
    return [
        None
        if row["score"][i] == 1 or row["candidate"][i] == row["candidate"][j]
        else bool(row["score"][j] > row["score"][i])
        for row in rows
    ]


def evaluate(screen, repeat, rule):
    if (
        not screen
        or len(screen) != len(repeat)
        or any(
            pairs.association(a) != pairs.association(b)
            for a, b in zip(screen, repeat, strict=True)
        )
    ):
        raise ValueError("Pair the same physical installations and menu")
    n = len(screen)
    samples = pairs.bootstrap(n, 2731512)
    i, j = (game.CODES.index(rule[k]) for k in ("first", "retry"))
    use = decide(screen, rule)
    chose = np.asarray([v is True for v in use])
    # Tied scores keep the original. Never reselect using repeat outcomes.
    new = np.where(chose, j, i)
    before, after = (np.asarray([r["score"] for r in group]) for group in (screen, repeat))
    base = after[:, i]
    final = after[np.arange(n), new]
    apparent = before[np.arange(n), new] - before[:, i]
    observed = final - base
    return dict(
        sites=n,
        retries=sum(v is not None for v in use),
        launches=8 * (n + sum(v is not None for v in use)),
        switched=[int(r["id"].split(".")[1]) for r, v in zip(screen, use, strict=True) if v],
        first_held=float(base.mean()),
        selected_held=float(final.mean()),
        first_complete=int((base == 1).sum()),
        selected_complete=int((final == 1).sum()),
        gained=int(((base < 1) & (final == 1)).sum()),
        lost=int(((base == 1) & (final < 1)).sum()),
        better=int((observed > 0).sum()),
        worse=int((observed < 0).sum()),
        apparent=pairs.interval(apparent, samples),
        gain=pairs.interval(observed, samples),
        shift=pairs.interval(observed - apparent, samples),
        left_on_table=pairs.interval(np.maximum(base, after[:, j]) - final, samples),
        ceiling=pairs.interval(after.max(1) - final, samples),
    )


def panels(training, diagnostic, repeated=None):
    if len(training) != 1536 or len(diagnostic) != 128:
        raise ValueError("Incomplete training games")
    ids = set()
    for i, r in enumerate(training):
        if r["id"] != f"train.{i:04d}" or r["stage"] != "train":
            raise ValueError("Changed original training IDs")
        key = tuple(r["installation"][k] for k in game.AXES)
        if key in ids:
            raise ValueError("Repeated training conditions")
        ids.add(key)
    base = {i: training[i] for i in SUBSET}
    finer = {}
    for i, r in zip(SUBSET, diagnostic, strict=True):
        if (
            r["id"] != f"resolution.{i:04d}"
            or r["stage"] != "resolution"
            or pairs.association(r) != pairs.association(base[i])
        ):
            raise ValueError("Changed diagnostic")
        pairs.check_game(r)
        finer[i] = r
    rule = choose_pair([row for i, row in enumerate(training) if i not in SUBSET])
    data = {"train": base, "resolution": finer}
    if repeated is not None:
        extra = labels.organize(repeated)
        for stage, group in data.items():
            if extra[stage] != group:
                raise ValueError("Different Shims outcomes in the repeat release")
        data = extra
    trials = {}
    for start in ("train", "resolution", "quarter"):
        if start not in data:
            continue
        for end, subset in data.items():
            if end == "train" or start == "quarter" and end not in ("quarter", "deep"):
                continue
            sites = sorted(subset)
            trials[f"{start}-{end}"] = evaluate(
                [data[start][i] for i in sites], [subset[i] for i in sites], rule
            )
    return dict(rule=rule, comparisons=trials)


def run(root, *, original=False, download=False):
    db = {}
    for k, selected in INPUTS.items():
        if original and k == REPEATS:
            continue
        if download:
            tables.obtain(k, tables=selected, out=root, limit_mb=10)
        db[k] = Snapshot(root / k, sha256=guide.read()["editions"][k]["manifest"])
    t = db["shims"]
    result = panels(
        list(game.training(t.root, sha256=t.sha256)),
        list(pairs.rows(t, "games", "resolution")),
        None if original else pairs.rows(db[REPEATS], "games", "train"),
    )
    return dict(
        script=digest(Path(__file__)), manifests={k: v.sha256 for k, v in db.items()}, **result
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=tables.DEFAULT)
    p.add_argument("--original", action="store_true", help="Only Shims at 20 fs and 5 fs")
    p.add_argument("--download", action="store_true")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--out", type=Path)
    dest.add_argument("--verify", type=Path)
    a = p.parse_args()
    result = run(a.root, original=a.original, download=a.download)
    if a.verify and json.loads(a.verify.read_bytes()) != result:
        raise ValueError("Changed rule or repeat results")
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print(result["rule"])
    for k, d in result["comparisons"].items():
        print(
            k,
            "retries",
            d["retries"],
            "switched",
            len(d["switched"]),
            "gain",
            d["gain"],
            "shift",
            d["shift"]["mean"],
        )


if __name__ == "__main__":
    main()
