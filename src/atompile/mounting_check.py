"""Read matched training panels and replay the mounting comparison without a model."""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import guide, tables
from . import mounting_labels as learn
from . import shim_game as game
from . import shim_results as pairs
from .snapshot import Snapshot

NAME = "mounting-repeats"
TABLES = (("games", "train"), ("labels", "train"), ("windows", "train"))
EVENTS = ("support", "clearance", "phase")


def check_windows(records, panels):
    """Match unique physical starts, including commands that share a measurement."""
    out = {}
    expected = {
        (r["id"], j, case): r["passed"][r["candidate"].index(j)][4 + k]
        for name in ("long", "deep")
        for r in panels[name].values()
        for j in set(r["candidate"])
        for k, case in enumerate(game.CASES)
    }
    for row in records:
        key = row["id"], row["candidate"], row["case"]
        if key not in expected:
            raise ValueError("Duplicate or unrecognized torque window")
        passed = expected.pop(key)
        n, end = row["requested_steps"], row["steps"]
        if (
            type(n) is not int
            or type(end) is not int
            or not 0 <= end <= n
            or not 2 <= n <= 2_000_000
            or n % 2
            or row["status"] not in {"unseated", "slipped", "collision", "completed"}
            or row["status"] == "completed"
            and end != n
        ):
            raise ValueError("Invalid torque duration")
        a, b = row["early"], row["late"]
        at_rest = row["status"] == "unseated"
        if (
            (a is not None) != (3 * end >= n)
            or (b is not None) != (end == n)
            or any(v is not None and not math.isfinite(v) for v in (a, b))
            or at_rest
            and (end or row["angles"] is not None)
            or not at_rest
            and (row["angles"] is None or len(row["angles"]) != 4)
        ):
            raise ValueError("Missing or incomplete speed window")
        if not at_rest:
            for p, y in zip((8, 16, 24, 48), row["angles"], strict=True):
                if (y is None) != (n * p > 48 * end) or y is not None and not math.isfinite(y):
                    raise ValueError("Invalid window boundary angle")
        for event in EVENTS:
            k = row["first_" + event]
            if k is not None and (at_rest or passed or type(k) is not int or not 0 <= k <= end):
                raise ValueError("Inconsistent first limit crossing")
        # The stored late speed is derived from the window endpoints and can
        # round differently from the solver at exactly either threshold.
        if passed and (row["status"] != "completed" or not 0.9 - 1e-10 <= b <= 1.1 + 1e-10):
            raise ValueError("A passing launch must keep up")
        out[key] = row
    if expected:
        raise ValueError("Missing torque windows")
    return out


def summarize(rows):
    counts = dict(
        physical=0, unseated=0, first_window=0, both=0, both_in=0, both_out=0, recovered=0, lost=0
    )
    events = {k: dict(through_16=0, after_16=0) for k in EVENTS}
    for r in rows:
        counts["physical"] += 1
        counts["unseated"] += int(r["status"] == "unseated")
        for k in EVENTS:
            step = r["first_" + k]
            if step is not None:
                events[k]["through_16" if step * 3 <= r["requested_steps"] else "after_16"] += 1
        if r["early"] is not None:
            counts["first_window"] += 1
        if r["late"] is not None:
            counts["both"] += 1
            seen = 0.9 <= r["early"] <= 1.1, 0.9 <= r["late"] <= 1.1
            counts[
                {
                    (True, True): "both_in",
                    (False, False): "both_out",
                    (False, True): "recovered",
                    (True, False): "lost",
                }[seen]
            ] += 1
    return dict(**counts, first_crossings=events)


def read(db, site=None, letter="A"):
    panels = learn.organize(pairs.rows(db, "games", "train"))
    targets = list(learn.labels(panels))
    if targets != list(pairs.rows(db, "labels", "train")):
        raise ValueError("Different targets from measured training games")
    windows = check_windows(pairs.rows(db, "windows", "train"), panels)
    if site is None:
        return dict(
            **learn.aggregate(panels),
            windows={
                name: summarize(r for r in windows.values() if r["id"].startswith(name + "."))
                for name in ("long", "deep")
            },
        )
    if site not in panels["train"] or letter not in tuple(game.CODES):
        raise ValueError("Choose a training site from 4 to 131 and mounting A through F")
    chosen = targets[site - 4]
    j = game.CODES.index(letter)
    index = chosen["candidate"][j]
    selected = [
        r
        for k, r in windows.items()
        if k[1] == index and k[0] in (f"long.{site:04d}", f"deep.{site:04d}")
    ]
    return dict(
        id=chosen["id"],
        mounting=letter,
        request=game.request(chosen, letter),
        short=chosen["short"],
        extended=chosen["extended"],
        stages={
            k: dict(score=g[site]["score"], passed=g[site]["passed"][j])
            for k, g in panels.items()
            if site in g
        },
        windows=selected,
    )


def configure(sub):
    p = sub.add_parser(
        NAME, help="Check which training mountings agree across timesteps and durations"
    )
    p.add_argument("--root", type=Path, default=tables.DEFAULT)
    p.add_argument("--download", action="store_true", help="Fetch the three paired training tables")
    p.add_argument("--limit-mb", type=int, default=10)
    p.add_argument("--site", type=int, help="Training installation number, 4 to 131")
    p.add_argument(
        "--mounting",
        choices=tuple(game.CODES),
        help="Show starts for this mounting at --site (default A)",
    )
    p.add_argument(
        "--request", type=Path, metavar="NEW_FILE", help="Export physical inputs for nanollm drives"
    )
    p.add_argument("--json", action="store_true")


def show(out):
    if "id" in out:
        code = out["mounting"]
        print(out["id"], "joint scores for A through F and pass decisions for", code)
        for name, row in out["stages"].items():
            print(
                f"{name:11}",
                *(f"{v:.4f}" for v in row["score"]),
                " ",
                "".join(map(str, row["passed"])),
            )
        for horizon in ("short", "extended"):
            r = out[horizon]
            if r is None:
                continue
            j = game.CODES.index(code)
            print(
                horizon,
                "shared winners",
                "".join(r["winners"]) or "none",
                code,
                "agreement",
                "".join("?" if v == -1 else str(v) for v in r["agreement"][j]),
            )
        print(
            "Start order is speed then torque. Each uses forward and reverse, moving then from rest."
        )
        print("? means the verdict changed.")
        return
    print("Mean score loss when choosing a winner on the first panel")
    for pair, r in out["paired"].items():
        loss = r["loss"]
        print(
            f"{pair:21} {loss['mean']:.5f}   90% [{loss['low']:.5f}, {loss['high']:.5f}]    {r['no_overlap']}/{r['sites']} without a common winner"
        )
    for key, r in out["stability"].items():
        print(
            key,
            "shared winner",
            r["shared_winner"],
            "of",
            r["sites"],
            "sites. Mixed labels",
            r["mixed"],
            "of",
            r["entries"],
        )
    for name, r in out["windows"].items():
        print(
            name,
            r["both"],
            "complete torque windows. Recovered speed",
            r["recovered"],
            "lost speed",
            r["lost"],
        )


def run(args):
    if (
        args.site is None
        and (args.request or args.mounting)
        or args.site is not None
        and args.site not in range(4, 132)
    ):
        raise ValueError("Choose a --site from 4 through 131")
    entry = guide.read()["editions"].get(NAME)
    if entry is None:
        raise ValueError("Install the guide containing Mounting Repeats")
    if args.download:
        tables.obtain(NAME, tables=TABLES, out=args.root, limit_mb=args.limit_mb)
    folder = args.root / NAME
    if not (folder / "manifest.json").is_file():
        raise ValueError("Use --download to obtain the public tables")
    db = Snapshot(folder, sha256=entry["manifest"])
    out = read(db, args.site, args.mounting or "A")
    if args.request:
        with args.request.open("x", encoding="utf-8") as f:
            f.write(json.dumps(out["request"], indent=2, allow_nan=False) + "\n")
    if args.json:
        print(json.dumps(dict(**out, manifest=db.sha256, tables=TABLES), indent=2, allow_nan=False))
    else:
        show(out)
