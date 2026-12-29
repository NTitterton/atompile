"""Choose a six-way mounting from the recorded training games alone."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import drive_choices, guide, tables
from . import shim_game as game

NEAREST = 32
TABLES = (("games", "train"),)
METHODS = ("neighbors", "fixed", "adjusted", "best")
DEMO = dict(
    start=0,
    span_error_angstrom=0.13,
    axial_error_angstrom=-0.34,
    load_pn_nm=925,
    pitch_ps=42,
    sigma_multiplier=1.0,
)


def menu(site):
    """Use the three fixed positions and apply the destination's measured correction."""
    _, dx, dz, *_ = drive_choices.condition(site, game.settings())
    dx = round(dx / 0.05) * 0.05
    dz = round(dz / 0.2) * 0.2
    return [
        dict(
            s8_mask=0,
            h16_mask=963,
            span=round(x - t * dx, 6),
            axial=round(z - t * dz, 6),
            clock=register,
        )
        for t in (0, 1)
        for x, z, register in game.BASES
    ]


def installation(value):
    """Accept physical measurements, or use a drives request and preserve its normalized input."""
    from nanollm.workshop import drive_replay

    if not isinstance(value, dict):
        raise ValueError("Expected an installation or a drive request")
    if "installation" not in value:
        value = {"installation": value}
    if "machine" not in value:
        # The input mounting does not enter the rule. Use a legal base for the unit check.
        x, z, register = game.BASES[0]
        value = dict(value, machine=dict(s8_mask=0, h16_mask=963, span=x, axial=z, clock=register))
    _, site = drive_replay.request(value)
    return dict(zip(game.AXES, site.vector, strict=True))


class Lookup:
    """The frozen Shims rules. No test table, checkpoint or simulator is required."""

    def __init__(self, folder=game.DIRECTORY, *, sha256=None):
        self.manifest = sha256 or guide.read()["editions"]["shims"]["manifest"]
        records = list(game.training(folder, sha256=self.manifest))
        self.sites = np.asarray(
            [[r["installation"][k] for k in game.AXES[1:]] for r in records], float
        )
        self.scores = np.asarray([r["score"] for r in records], float)
        self.ids = [r["id"] for r in records]

    def choose(self, site, method="neighbors"):
        if method not in METHODS or not isinstance(site, dict) or set(site) != set(game.AXES):
            raise ValueError("Expected a Shims rule and a normalized installation")
        machines = menu(site)
        x = np.asarray([site[k] for k in game.AXES[1:]], float)
        d = np.square(self.sites - x).sum(1)
        order = np.argsort(d, kind="stable")[:NEAREST]
        scores = self.scores[order] if method == "neighbors" else self.scores
        actions = (
            range(3) if method == "fixed" else range(3, 6) if method == "adjusted" else range(6)
        )
        # Entries are multiples of 1/16. The original rule uses integer units.
        totals = scores.sum(0)
        winner = max(actions, key=totals.__getitem__)
        letter = game.CODES[winner]
        return dict(
            method=method,
            manifest=self.manifest,
            mounting=letter,
            allowed="".join(game.CODES[k] for k in actions),
            games=len(scores),
            mean_scores=dict(zip(game.CODES, scores.mean(0).tolist(), strict=True)),
            neighbors=[dict(id=self.ids[i], squared_distance=float(d[i])) for i in order]
            if method == "neighbors"
            else [],
            request=game.request(dict(installation=site, machines=machines), letter),
        )


def configure(sub):
    p = sub.add_parser(
        "suggest-shim", help="Choose a mounting for your own installation from Shims training games"
    )
    point = p.add_mutually_exclusive_group(required=True)
    point.add_argument(
        "--demo", action="store_true", help="Use an example installation with known errors"
    )
    point.add_argument("--input", type=Path, help="Physical installation JSON or a drives request")
    p.add_argument("--method", choices=METHODS, default="neighbors")
    p.add_argument(
        "--root", type=Path, default=tables.DEFAULT, help="Parent of the Shims directory"
    )
    p.add_argument("--download", action="store_true", help="Fetch only games/train")
    p.add_argument("--limit-mb", type=int, default=10)
    p.add_argument("--request", type=Path, help="Write a new file for nanollm drives")
    p.add_argument("--json", action="store_true", help="Include all six scores and neighbor IDs")


def run(args):
    site = installation(DEMO if args.demo else json.loads(args.input.read_bytes()))
    if "shims" not in guide.read()["editions"]:
        raise ValueError("Install a table guide containing Shims")
    if args.download:
        tables.obtain("shims", tables=TABLES, out=args.root, limit_mb=args.limit_mb)
    folder = args.root / "shims"
    if not (folder / "manifest.json").is_file():
        raise ValueError("Use --download to fetch games/train")
    result = Lookup(folder).choose(site, args.method)
    if args.request:
        with args.request.open("x", encoding="utf-8") as f:
            json.dump(result["request"], f, indent=2, allow_nan=False)
            f.write("\n")
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        b = result["request"]["machine"]
        print(
            "Mounting",
            result["mounting"],
            "by",
            result["method"],
            "over",
            result["games"],
            "training games",
        )
        print(
            f"Spacing {b['span']:.6f} Å   axial offset {b['axial']:.6f} Å   register {b['clock']}"
        )
        print("S8 mask", b["s8_mask"], "  H16 mask", b["h16_mask"])
        print(
            "Training means", "   ".join(f"{k} {v:.5f}" for k, v in result["mean_scores"].items())
        )
        print("This installation still needs a simulation.")
