"""Inspect one frozen deployment or recover aggregate results from two tables."""

from __future__ import annotations

import json
from pathlib import Path

from . import guide, shim_game, tables
from . import rebuild_game as game
from . import rebuild_results as scores
from .snapshot import Snapshot

# Each pair is the maximum step in fs, then the number of pitches.
MODES = dict(screen=(20, 16), test=(5, 16), refine=(1.25, 16), endurance=(5, 48))


def result(bits):
    """The reward at a uniformly chosen start, with an extra half for passing all eight."""
    bits = game.binary(bits, (8,)).tolist()
    return dict(passed=bits, score=(sum(bits) + 8 * all(bits)) / 16)


def resolve(site, feedback, offer=None, answer=None):
    """Deploy on the strength of the two coarse observations alone."""
    draft = result(feedback)
    retry = not all(draft["passed"])
    if retry:
        if offer not in game.MOVES[1:] or answer is None:
            raise ValueError("A failed draft needs one letter and its eight results")
        alternative = result(answer)
        installed = offer if alternative["score"] > draft["score"] else "start"
    elif offer is not None or answer is not None:
        raise ValueError("Skip the retry after a complete draft")
    else:
        alternative = None
        installed = "start"
    return dict(
        draft=draft,
        offer=offer,
        alternative=alternative,
        launches=16 if retry else 8,
        installed=installed,
        request=game.request(site, installed),
    )


def targeted(j):
    if type(j) is not int or j not in range(8):
        raise ValueError("Expected a tester digit from 0 to 7")
    return dict(action=j, drive=shim_game.STARTS[j // 4], case=shim_game.CASES[j % 4])


def example(groups, players, i, policy, seed=None, variant="observed"):
    """Resolve the offer using the screen. Read the graded outcomes afterwards."""
    if (
        type(i) is not int
        or i not in range(len(groups["screen"]))
        or policy not in scores.PLAYERS
        or variant not in scores.MODES
        or (variant == "swapped" and policy not in scores.MODELS)
    ):
        raise ValueError("Unknown Rebuild site, proposal method or feedback variant")
    if policy in scores.LEARNED:
        if type(seed) is not int or seed not in scores.SEEDS:
            raise ValueError("Choose a fitted seed")
        j = scores.SEEDS.index(seed)
    else:
        if seed is not None:
            raise ValueError("Only a fitted designer has a seed")
        j = 0
    screen = groups["screen"][i]
    x = screen["installation"]
    feedback = screen["feedback"]
    sent = feedback if variant == "observed" else game.swap(feedback)
    proposed = 1 + int(players.picks(policy, variant, proposal=True)[j, i])
    installed = int(players.picks(policy, variant)[j, i])
    letter = game.MOVES[proposed]
    plus = () if all(feedback) else (letter, screen["passed"][proposed])
    d = resolve(x, feedback, *plus)
    if game.MOVES[installed] != d["installed"]:
        raise ValueError("Choice disagrees with the recorded screen")
    target = None
    if policy == "league":
        target = targeted(int(players.picks("tester", variant, proposal=True)[j, i]))
    comparison = {}
    for stage in scores.STAGES:
        if i >= len(groups[stage]):
            continue
        row = groups[stage][i]
        if scores.associated(row) != scores.associated(screen):
            raise ValueError("Different assembly or observation")
        dt, pitches = MODES[stage]
        comparison[stage] = dict(
            maximum_step_fs=dt,
            pitches=pitches,
            draft=result(row["passed"][0]),
            installed=result(row["passed"][installed]),
            changed_starts=[
                k
                for k, (a, b) in enumerate(
                    zip(screen["passed"][installed], row["passed"][installed], strict=True)
                )
                if a != b
            ],
        )
    return dict(
        id=screen["id"],
        policy=policy,
        seed=seed,
        feedback_variant=variant,
        visible_feedback=sent,
        proposed=letter,
        tester=target,
        measurements=comparison,
        **d,
    )


def configure(sub):
    p = sub.add_parser("rebuild", help="Inspect a one-retry deployment or score Rebuild players")
    p.add_argument("--root", type=Path, default=tables.DEFAULT, help="Parent of the rebuild folder")
    p.add_argument("--download", action="store_true", help="Get the two small test tables")
    p.add_argument("--limit-mb", type=int, default=10)
    p.add_argument("--site", type=int, help="Inspect one installation from 0 through 383")
    p.add_argument(
        "--policy", choices=scores.PLAYERS, help="Proposal rule for a site, default league"
    )
    p.add_argument(
        "--seed", type=int, choices=scores.SEEDS, help="Fitted designer seed, default first"
    )
    p.add_argument(
        "--swapped", action="store_true", help="Inspect a model given reversed draft directions"
    )
    p.add_argument("--request", type=Path, help="Export the installed assembly for nanollm drives")
    p.add_argument("--json", action="store_true", help="Include the full record")


def show_site(out):
    print(out["id"], out["policy"], out["seed"] or "", out["feedback_variant"])
    if out["offer"] is None:
        print("All eight starts passed. No retry.")
    else:
        print("Offered", out["offer"], "and installed", out["installed"])
    if out["tester"] is not None:
        t = out["tester"]
        print("Tester", t["action"], t["drive"], t["case"])
    print("Actual draft at 20 fs", "".join(map(str, out["draft"]["passed"])))
    print("Installed machine   fs  pitches   speed  torque   score")
    for stage, rec in out["measurements"].items():
        installed = rec["installed"]
        bits = "".join(map(str, installed["passed"]))
        print(
            f"{stage:14}  {rec['maximum_step_fs']:5g}      {rec['pitches']:3}    {bits[:4]}    {bits[4:]}   {installed['score']:.4f}"
        )
    print("Each drive uses forward and reverse, moving then from rest. 1 means pass.")
    b = out["request"]["machine"]
    print(
        "S8 mask",
        b["s8_mask"],
        "H16 mask",
        b["h16_mask"],
        "nominal spacing",
        b["span"],
        "Å, axial offset",
        b["axial"],
        "Å, register",
        b["clock"],
    )


def show_report(out):
    panel = out["panels"]["test"]
    print(panel["sites"], "installations, fixed at 20 fs and measured at 5 fs")
    print(panel["retries"], "retries. A policy uses", panel["policy_starts"], "starts to choose.")
    print("Method           Score    All eight by seed or fixed rule")
    for name, values in panel["policies"].items():
        print(f"{name:14} {values['score']:.5f}  ", *values["all_eight"])
    print("Uniform retry in expectation", round(panel["uniform"]["score"], 5))
    print("Self-play minus supervision, paired 90% intervals")
    for k, q in out["panels"].items():
        p = q["differences"]["league-supervised"]["score"]
        print(f"{k:12} n={q['sites']:3}   {p['mean']:+.5f}  [{p['low']:+.5f}, {p['high']:+.5f}]")


def run(args):
    policy = args.policy or "league"
    if args.site is None and any([args.policy, args.seed, args.swapped, args.request]):
        raise ValueError("Supply --site for an individual deployment")
    if args.site is not None and args.site not in range(game.STAGES["screen"]):
        raise ValueError("Choose a site from 0 to 383")
    if args.swapped and policy not in scores.MODELS:
        raise ValueError("Swapped feedback is available only for model predictions")
    if args.seed is not None and policy not in scores.LEARNED:
        raise ValueError("Only a fitted designer has a seed")
    if args.request and (args.request.exists() or args.request.is_symlink()):
        raise FileExistsError("Use a new file for --request")
    edition = guide.read()["editions"].get("rebuild")
    if not edition:
        raise ValueError("Use an AtomPile guide containing Rebuild")
    if args.download:
        tables.obtain("rebuild", tables=scores.TABLES, out=args.root, limit_mb=args.limit_mb)
    path = args.root / "rebuild"
    if not (path / "manifest.json").is_file():
        raise ValueError("Use --download to fetch the Rebuild test tables")
    db = Snapshot(path, sha256=edition["manifest"])
    groups, players = scores.read(db)
    if args.site is None:
        out = scores.report(groups, players)
    else:
        seed = (args.seed or scores.SEEDS[0]) if policy in scores.LEARNED else None
        out = example(
            groups, players, args.site, policy, seed, "swapped" if args.swapped else "observed"
        )
        if args.request:
            with args.request.open("x", encoding="utf-8") as f:
                json.dump(out["request"], f, indent=2, allow_nan=False)
                f.write("\n")
    if args.json:
        print(json.dumps(dict(manifest=db.sha256, **out), indent=2, allow_nan=False))
    elif args.site is None:
        show_report(out)
    else:
        show_site(out)
