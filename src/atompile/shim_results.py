"""Reconstruct Shims comparisons and drive requests using only public tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import drive_choices, guide, tables
from . import shim_game as game
from .snapshot import Snapshot

SEEDS = (2731503, 2731504, 2731505)
ROLES = ("supervised", "direct", "league", "tester")
CONTROLS = ("fixed", "adjusted", "best", "neighbors")
DESIGNERS = ("league", "supervised", "direct", "base", *CONTROLS)
SIZES = dict(test=256, refine=32, endurance=48)
KEYS = (("base", None), *((k, s) for s in SEEDS for k in ROLES), *((k, None) for k in CONTROLS))
TEST = (("games", "test"), ("decisions", "test"))
RESOLUTION = (("games", "train"), ("games", "resolution"))


def rows(db, table, split):
    for batch in db.batches(table, split):
        yield from batch.to_pylist()


def association(row):
    return tuple(row[k] for k in ("installation", "prompt", "machines", "candidate"))


def check_game(row):
    game.matrix(row)
    site = row["installation"]
    if set(site) != set(game.AXES):
        raise ValueError("Unrecognized installation")
    _, dx, dz, *_ = drive_choices.condition(site, game.settings())
    dx, dz = round(dx / 0.05) * 0.05, round(dz / 0.2) * 0.2
    builds = [
        dict(
            s8_mask=0,
            h16_mask=963,
            span=round(x - adjust * dx, 6),
            axial=round(z - adjust * dz, 6),
            clock=clock,
        )
        for adjust in (0, 1)
        for x, z, clock in game.BASES
    ]
    candidate = [builds.index(b) for b in builds]
    if (
        row["machines"] != builds
        or row["candidate"] != candidate
        or not row["prompt"]
        or len(row["work"]) != 6
        or not np.isfinite(row["work"]).all()
        or min(row["work"]) < 0
        or any(row[k][i] != row[k][j] for k in ("work", "passed") for i, j in enumerate(candidate))
    ):
        raise ValueError("Different installation, machine or duplicated outcome")


def check_decision(row, action):
    key = action["policy"], action["seed"]
    j = action["action"]
    tester = key[0] == "tester"
    menu = "01234567" if tester else game.CODES
    if (
        action["id"] != row["id"]
        or key not in KEYS
        or action["role"] != ("tester" if tester else "designer")
        or type(j) is not int
        or j not in range(len(menu))
        or action["symbol"] != menu[j]
        or action["candidate"] != (None if tester else row["candidate"][j])
        or action["score"] != (None if tester else row["score"][j])
    ):
        raise ValueError("Unmatched decision or result")
    z, alt = action["logits"], action["alternate"]
    if key[0] in CONTROLS:
        if z is not None or alt is not None:
            raise ValueError("A training rule has no language logits")
    elif (
        np.shape(z) != (len(menu),)
        or not np.isfinite(z).all()
        or j != int(np.argmax(z))
        or type(alt) is not int
        or alt not in range(len(menu))
    ):
        raise ValueError("Different prediction from recorded scores")
    return key


def read(db):
    """Join all three panels by ID. Compare each repeat to the same deployment."""
    decisions = {}
    for action in rows(db, "decisions", "test"):
        decisions.setdefault(action["id"], []).append(action)
    games = iter(rows(db, "games", "test"))
    panels = {}
    for panel, n in SIZES.items():
        items = panels[panel] = []
        for i in range(n):
            row = next(games, None)
            if not row or row["id"] != f"{panel}.{i:04}" or row["stage"] != panel:
                raise ValueError("Missing or reordered Shims games")
            check_game(row)
            actions = {}
            for a in decisions.pop(row["id"], ()):
                k = check_decision(row, a)
                if k in actions:
                    raise ValueError("Duplicate decision")
                actions[k] = a
            if set(actions) != set(KEYS):
                raise ValueError("Missing player or control")
            if panel != "test":
                prior, original = panels["test"][i]
                if association(prior) != association(row) or any(
                    a[f] != original[k][f]
                    for k, a in actions.items()
                    for f in ("action", "alternate", "logits")
                ):
                    raise ValueError("Repeat changed deployment")
            items.append((row, actions))
    first = panels["test"]
    if (
        decisions
        or next(games, None) is not None
        or len({p["prompt"] for p, _ in first}) != len(first)
        or len({tuple(r["installation"][k] for k in game.AXES) for r, _ in first}) != len(first)
    ):
        raise ValueError("Extra or duplicated installation data")
    return panels


def interval(values, draws):
    sample = values[draws].mean(1)
    lo, hi = np.percentile(sample, [5, 95])
    return dict(mean=float(values.mean()), low=float(lo), high=float(hi))


def bootstrap(n, seed):
    return np.random.default_rng(seed).integers(n, size=(8192, n))


def selections(items, role):
    return np.asarray(
        [[a[role, s if role in ROLES else None]["action"] for _, a in items] for s in SEEDS]
    )


def summarize(items):
    """Average the three seeds at each installation before resampling installations."""
    n = len(items)
    verdicts = np.array([row["passed"] for row, _ in items], dtype=bool)
    unit = np.array([row["score"] for row, _ in items])
    scores = {}
    stats = {}
    for role in (*DESIGNERS, *game.CODES, "oracle"):
        if role == "oracle":
            picks = np.tile(unit.argmax(1), (3, 1))
        elif role in game.CODES:
            picks = np.full((3, n), game.CODES.index(role))
        else:
            picks = selections(items, role)
        hits = verdicts[np.arange(n), picks]
        joint = unit[np.arange(n), picks]
        scores[role] = joint.mean(0)
        stats[role] = dict(
            score=float(joint.mean()),
            by_seed=joint.mean(1).tolist(),
            complete=hits.all(2).sum(1).tolist(),
            speed=hits[:, :, :4].sum((1, 2)).tolist(),
            torque=hits[:, :, 4:].sum((1, 2)).tolist(),
            counts=np.bincount(picks.ravel(), minlength=6).tolist(),
        )
    scores["uniform"] = unit.mean(1)
    samples = bootstrap(n, 2731506)
    pairs = [("league", k) for k in (*DESIGNERS[1:], "uniform")] + [
        ("direct", "supervised"),
        ("adjusted", "fixed"),
        ("D", "A"),
        ("E", "B"),
        ("F", "C"),
    ]
    paired = {f"{a}-{b}": interval(scores[a] - scores[b], samples) for a, b in pairs}
    return dict(
        installations=n,
        seeds=SEEDS,
        results=stats,
        uniform=float(scores["uniform"].mean()),
        paired=paired,
    )


def repeats(panels):
    """Pair each deployment with its original result, holding the set of sites fixed."""
    # read() already checks both the installation and the selected action on every repeat.
    masks = {}
    values = {}
    limits = {}
    for name, items in panels.items():
        verdicts = np.array([row["passed"] for row, _ in items], dtype=bool)
        possible = verdicts.any(axis=1)
        any_complete = verdicts.all(axis=2).any(axis=1)
        limits[name] = dict(
            complete_possible=int(any_complete.sum()),
            incompatible=int((possible.all(axis=1) & ~any_complete).sum()),
            impossible=int((~possible.all(axis=1)).sum()),
            unavoidable=(~possible).sum(axis=0).tolist(),
        )
        masks[name] = {}
        values[name] = {}
        for role in DESIGNERS:
            k = selections(items, role)
            hits = verdicts[np.arange(len(items)), k]
            masks[name][role] = hits.all(axis=2)
            # Sum integer payoffs over the fitted seeds before comparing policies.
            values[name][role] = (8 * hits.all(2) + hits.sum(2)).sum(0)

    n_common = min(map(len, panels.values()))
    survivors = {}
    for role in DESIGNERS:
        valid = np.logical_and.reduce([group[role][:, :n_common] for group in masks.values()])
        survivors[role] = [np.flatnonzero(seed).tolist() for seed in valid]

    pairs = (("league", "supervised"), ("league", "neighbors"), ("neighbors", "supervised"))
    comparison = {}
    for name, outcomes in values.items():
        n = len(panels[name])
        draws = bootstrap(n, 2731506)
        comparison[name] = group = {}
        for a, b in pairs:
            observed = outcomes[a] - outcomes[b]
            old = values["test"][a][:n] - values["test"][b][:n]
            unit = 16 * len(SEEDS)
            answer = group[f"{a}-{b}"] = dict(
                gap=interval(observed / unit, draws),
                better=int((observed > 0).sum()),
                worse=int((observed < 0).sum()),
                tied=int((observed == 0).sum()),
            )
            if name != "test":
                answer.update(
                    original=interval(old / unit, draws),
                    shift=interval((observed - old) / unit, draws),
                )
    return dict(
        matched_sites=n_common,
        seeds=SEEDS,
        survivors=survivors,
        limits=limits,
        comparisons=comparison,
    )


def show_repeats(out):
    print(out["matched_sites"], "sites in every panel. All eight starts passed on every run at")
    for role, groups in out["survivors"].items():
        print(role, "  ".join(str(ids) for ids in (groups if role in ROLES else groups[:1])))
    print("Fitted policies show separate lists in seed order", *out["seeds"])
    print("Paired score difference and 90% interval. Shift uses the same original sites.")
    for panel, group in out["comparisons"].items():
        for key, item in group.items():
            print(panel, key, "better/worse/tied", item["better"], item["worse"], item["tied"])
            for field in ("original", "gap", "shift"):
                if field in item:
                    v = item[field]
                    print(f"    {field:8} {v['mean']:+.5f}   [{v['low']:+.5f}, {v['high']:+.5f}]")


def resolution(db):
    """The scheduled training-only timestep diagnostic. Never load a test row."""
    subset = list(game.training(db.root, sha256=db.sha256))[4:132]
    fine = list(rows(db, "games", "resolution"))
    if len(fine) != 128:
        raise ValueError("Missing finer training repeats")
    for i, (a, b) in enumerate(zip(subset, fine, strict=True), 4):
        if (
            b["id"] != f"resolution.{i:04}"
            or b["stage"] != "resolution"
            or association(a) != association(b)
        ):
            raise ValueError("Unmatched training repeats")
        check_game(b)
    old, new = (np.array([v["passed"] for v in group]) for group in (subset, fine))
    samples = bootstrap(128, 2731508)
    unique = np.asarray([[j == k for j, k in enumerate(t["candidate"])] for t in subset])

    def changes(a, b):
        delta = a != b
        return dict(
            total=int(delta.size),
            changes=int(delta.sum()),
            physical=int(delta[unique].size),
            physical_changes=int(delta[unique].sum()),
            rate=interval(delta.mean((1, 2)), samples),
        )

    before, after = (np.asarray([r["score"] for r in group]) for group in (subset, fine))
    win = before == before.max(1, keepdims=True)
    regret = after.max(1) - (after * win).sum(1) / win.sum(1)
    return dict(
        installations=128,
        speed=changes(old[:, :, :4], new[:, :, :4]),
        torque=changes(old[:, :, 4:], new[:, :, 4:]),
        regret=interval(regret, samples),
    )


def example(item, policy, seed):
    row, actions = item
    picked = actions[policy, seed if policy in ROLES else None]["symbol"]
    j = actions["tester", seed]["action"]
    return dict(
        id=row["id"],
        policy=policy,
        seed=seed,
        mounting=picked,
        tester=j,
        drive=game.STARTS[j // 4],
        case=game.CASES[j % 4],
        request=game.request(row, picked),
        actions={
            k: dict(passed=row["passed"][i], score=row["score"][i], work=row["work"][i])
            for i, k in enumerate(game.CODES)
        },
    )


def show(out):
    if "comparisons" in out:
        return show_repeats(out)
    if "id" in out:
        print(out["id"], out["policy"], out["seed"], "chose", out["mounting"])
        print("Tester chose", out["tester"], out["drive"], out["case"])
        print("    Speed Torque    Score")
        for code, item in out["actions"].items():
            y = "".join(str(x) for x in item["passed"])
            mark = "*" if code == out["mounting"] else " "
            print(f"{code} {mark}  {y[:4]}   {y[4:]}    {item['score']:.4f}")
        print("1 means pass. The four columns are forward, reverse, cold forward and cold reverse.")
        return
    if "regret" in out:
        print(out["installations"], "training installations at 20 fs and 5 fs")
        for key in ("speed", "torque"):
            item = out[key]
            print(
                key,
                f"{item['changes']}/{item['total']} changed labels across letters,",
                f"{item['physical_changes']}/{item['physical']} across distinct builds",
            )
        print("Mean fine score lost by choosing a coarse winner", round(out["regret"]["mean"], 6))
        return
    print(
        out["panel"], out["installations"], "installations. All eight counts by seed", *out["seeds"]
    )
    for role, data in out["results"].items():
        counts = "  ".join(f"{v:3d}" for v in data["complete"])
        print(f"{role:12} score {data['score']:.5f}    {counts}")
    print("uniform      score", f"{out['uniform']:.5f}")
    print("Paired score differences with 90% bootstrap intervals")
    for k, d in out["paired"].items():
        print(f"{k:19} {d['mean']:+.5f}   [{d['low']:+.5f}, {d['high']:+.5f}]")


def configure(sub):
    p = sub.add_parser("shims", help="Compare mounting policies or export one Shims deployment")
    p.add_argument("--root", type=Path, default=tables.DEFAULT, help="Parent of the Shims folder")
    p.add_argument("--download", action="store_true", help="Fetch the two required public tables")
    p.add_argument("--limit-mb", type=int, default=10)
    p.add_argument("--panel", choices=tuple(SIZES), default="test")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument(
        "--repeats", action="store_true", help="Match finer and longer runs to the original sites"
    )
    scope.add_argument(
        "--resolution", action="store_true", help="Compare 128 training games at 20 and 5 fs"
    )
    scope.add_argument(
        "--site", type=int, help="Show all eight starts per option at this zero-based test index"
    )
    p.add_argument("--policy", choices=DESIGNERS, help="Designer for --site, defaults to league")
    p.add_argument(
        "--seed", type=int, choices=SEEDS, help="Seed for --site, defaults to the first run"
    )
    p.add_argument(
        "--request", type=Path, metavar="NEW_FILE", help="Save the --site choice for nanollm drives"
    )
    p.add_argument("--json", action="store_true")


def run(args):
    if args.site is None and (args.policy or args.seed or args.request):
        raise ValueError("Choose a --site to set the designer, seed or output path")
    if args.repeats and args.panel != "test":
        raise ValueError("--repeats uses every test panel")
    if args.resolution and args.panel != "test":
        raise ValueError("--resolution only uses the training panel")
    if args.site is not None and args.site not in range(SIZES[args.panel]):
        raise ValueError("Site outside the selected panel")
    needed = RESOLUTION if args.resolution else TEST
    registry = guide.read()["editions"]
    if "shims" not in registry:
        raise ValueError("Install a guide containing the Shims release")
    if args.download:
        tables.obtain("shims", tables=needed, out=args.root, limit_mb=args.limit_mb)
    folder = args.root / "shims"
    if not (folder / "manifest.json").is_file():
        raise ValueError("Use --download to fetch the public Shims tables")
    db = Snapshot(folder, sha256=registry["shims"]["manifest"])
    if args.resolution:
        out = resolution(db)
    elif args.repeats:
        out = repeats(read(db))
    else:
        panel = read(db)[args.panel]
        if args.site is None:
            out = summarize(panel)
            out["panel"] = args.panel
        else:
            out = example(panel[args.site], args.policy or "league", args.seed or SEEDS[0])
            if args.request:
                text = json.dumps(out["request"], allow_nan=False, indent=2)
                with args.request.open("x", encoding="utf-8") as f:
                    f.write(text + "\n")
    out.update(manifest=db.sha256, tables=needed)
    if args.json:
        print(json.dumps(out, indent=2, allow_nan=False))
    else:
        show(out)
