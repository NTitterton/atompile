"""Check the regularized tester against both conditional and constant best responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors.numpy import load_file

from atompile import load_incentives as api
from atompile.fetch import digest

tables, m = api.tables, api.m
ROOT = Path("reports")
FITS = {
    "plain": (
        ROOT / "pair-trial-fit.json",
        "cd197f286a4ae7902d56f71e156a33d756ed40484f917d1f0507f8283877b30c",
    ),
    "informed": (
        ROOT / "load-feedback-fit.json",
        "b277f8eef89572844a9d56746f2288a28a81161e2020df129a79c11a5ef1f69d",
    ),
}
TRAIN = "511f9ef96db287400a16a81e5b905d366fcbf85869695f0edcce8fd7ae8de6dd"
CONTROL = Path("configs/whole-pattern.json")
PICKS = ROOT / "load-feedback-choices.json"
RESULTS = ROOT / "load-feedback-results.json"


def read(path, pin):
    if path.is_symlink() or not path.is_file() or digest(path) != pin:
        raise ValueError("Wrong evidence")
    return json.loads(path.read_bytes())


def signed(folder, seed, expected):
    """Accept a public logits/ folder or pre-export model folder with identical content."""
    rel = "base" if seed is None else f"{seed}-scores"
    pub = folder / "logits" / (rel + ".safetensors")
    raw = folder / "base.safetensors" if seed is None else folder / str(seed) / "scores.safetensors"
    path = pub if pub.exists() else raw
    if (
        folder.is_symlink()
        or path.parent.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 8_000_000
        or digest(path) != expected
    ):
        raise ValueError("Wrong training logits")
    return load_file(path)


def training(args):
    table = tables.prior.evidence(args.data, sha256=TRAIN)
    rounds = list(tables.prior.rounds(table, "train"))
    games = api.game(rounds)
    groups = [(r.register, r.first) for r in tables.train]
    results = {}
    for view, (path, key) in FITS.items():
        ref = read(path, key)
        folder = getattr(args, view)
        raw = ref["run"]
        base = signed(folder, None, raw["base"])["base"]
        seeds = {}
        for seed in api.g.game.SEEDS:
            z = signed(folder, seed, raw["seeds"][str(seed)]["files"]["scores.safetensors"])
            record = api.paired(base, z["league"], z["tester"], games, groups)
            if (
                record["hard"]["learned"]["frequency"]
                != ref["training_metrics"][f"tester-{seed}"]["frequency"]
            ):
                raise ValueError("Different training decisions")
            seeds[str(seed)] = record
        results[view] = seeds
    return TRAIN, results


def test_panel(args):
    """Require the completed trial grades and a released dataset before reading trials."""
    proof = json.loads((ROOT / "load-feedback-audit.json").read_bytes())
    release = json.loads((ROOT / "load-feedback-dataset.json").read_bytes())
    if (
        digest(PICKS) != release["choices"]
        or digest(RESULTS) != release["sources"]["results.json"]
        or release["sha256"] != proof["dataset"]
        or release["choices"] != proof["choices"]
    ):
        raise ValueError("Need completed Load Feedback choices and results first")
    db = tables.evidence(args.data, sha256=release["sha256"])
    blocked = tables.prior.source.w.exclusions(db)
    ref = tables.prior.library(list(tables.rounds(db, "train", blocked)), blocked)
    probes = [
        tables.unpack("test", i, x, blocked) for i, x in enumerate(tables.rows(db, "games", "test"))
    ]
    picks, _, scores = tables.decisions(db, probes, blocked, ref)
    if picks != read(PICKS, release["choices"])["picks"]:
        raise ValueError("New decisions")
    games = api.game(list(tables.rounds(db, "test", blocked)))
    groups = [(r.register, r.first) for r in tables.api.REQUESTS]
    result = {}
    for trained, prompt in m.CROSSES:
        z = scores[prompt]
        seeds = {}
        for seed in api.g.game.SEEDS:
            a, b = (m.key(trained, prompt, m.a.label(seed, k)) for k in ("league", "tester"))
            seeds[str(seed)] = api.paired(z["base"], z[a], z[b], games, groups)
        result[trained + "/" + prompt] = seeds
    return release["sha256"], result


def rounded(item):
    if isinstance(item, dict):
        return {k: rounded(x) for k, x in item.items()}
    if isinstance(item, list):
        return [rounded(x) for x in item]
    if isinstance(item, float):
        return round(item, 9) + 0.0
    return item


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=("training", "test"))
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--plain", type=Path)
    cli.add_argument("--informed", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    early = args.part == "training"
    if early and not (args.plain and args.informed) or not early and (args.plain or args.informed):
        cli.error("Supply two score folders for the training analysis only")
    file = ROOT / ("load-incentives-" + args.part + ".json")
    if file.is_symlink() or file.exists() != args.verify:
        cli.error("Use a fresh output for --record or an existing one for --verify")
    cfg = json.loads(CONTROL.read_bytes())["fit"]
    if cfg["tester_kl"] * api.g.SCALE != api.TEMPERATURE or cfg["seeds"] != list(api.g.game.SEEDS):
        raise ValueError("Wrong incentive scale or seeds")
    manifest, scores = (training if early else test_panel)(args)
    report = dict(
        version="load-incentives-1",
        split=args.part,
        data=manifest,
        fit={k: v[1] for k, v in FITS.items()},
        temperature=api.TEMPERATURE,
        settings=digest(CONTROL),
        tools={
            mod.__name__: digest(Path(mod.__file__))
            for mod in (api, m, tables, api.g, m.a, tables.prior)
        },
        reader=digest(Path(__file__)),
        results=rounded(scores),
    )
    body = (json.dumps(report, allow_nan=False, indent=2) + "\n").encode()
    if len(body) > 250000:
        raise ValueError("Oversized diagnostic")
    if args.record:
        with file.open("xb") as out:
            out.write(body)
    if file.read_bytes() != body:
        raise ValueError("Different response estimates")
    print(file, digest(file), flush=True)


if __name__ == "__main__":
    main()
