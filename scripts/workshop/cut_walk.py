"""Freeze the physical search space, then the sign forecasts, then score Cut Walk."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from atompile import cut_policies as model
from atompile import sign_choices as signs
from atompile.fetch import digest
from examples.benchmark import cut_walk as game

RULE = Path("configs/cut-walk.json")
PROTOCOL = "3866f9b5e387b6090a65cb349b94753ca39536ade3a7d69583e37f6800d1c6ae"
PLAN = Path("reports/cut-walk-plan.json")
FORECAST = Path("reports/cut-walk-forecasts.json")
REPORT = Path("reports/cut-walk.json")
PATHS = REPORT.with_suffix(".json.gz")
LIMIT = 4_000_000


def registration():
    if RULE.is_symlink() or digest(RULE) != PROTOCOL:
        raise ValueError("Changed Cut Walk protocol")
    cfg = game.parse(RULE.read_bytes())
    for name, pin in cfg["inputs"].items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or digest(path) != pin:
            raise ValueError("Changed Cut Walk input " + name)
    board = game.catalog()
    stamp = game.files.digest(game.files.encode(board) + b"\n")
    sizes = model.plan(board)
    if (
        cfg["catalog"] != stamp
        or cfg["version"] != board["version"]
        or cfg["budget"] != game.SWAPS
        or cfg["components"] != game.COMPONENTS
        or cfg["paths"] != {k: v["paths"] for k, v in sizes.items()}
        or cfg["masses_mDa"] != game.MASS
        or tuple(cfg["forecasters"]) != model.FORECASTERS
        or tuple(cfg["rankings"]) != model.RANKINGS
        or tuple(cfg["primary"][1:3]) != model.PRIMARY
        or cfg["primary"][0] != "four"
        or 10 ** cfg["decimals"] != model.UNIT
    ):
        raise ValueError("Changed move, policy or scoring conditions")
    return board, dict(
        version="cut-walk-plan-1",
        protocol=PROTOCOL,
        script=digest(Path(__file__)),
        inputs=cfg["inputs"],
        catalog=stamp,
        groups=sizes,
        players=list(model.PLAYERS),
    )


def frozen(board, plan, predictions):
    source = game.PINS["sign-examples"]
    examples, raw = signs.verify(source, predictions)
    if [r["name"] for r in examples["evaluation"]] != sorted(board["gears"]):
        raise ValueError("Different fresh wheel roster")
    decisions = signs.summary(examples, raw)
    orders = game.read("all-cuts-ranks", game.PINS["all-cuts-ranks"])["ranks"]
    values = model.forecasts(board, decisions, orders)
    return dict(
        version="cut-walk-forecasts-1",
        protocol=PROTOCOL,
        plan=plan,
        predictions=predictions,
        **values,
    )


def payload(routes):
    return {
        name: game.transfer.lines(dict(start=k, moves=plays[k]) for k in sorted(plays))
        for name, plays in sorted(routes.items())
    }


def tournament(board, forecasts, pin, reverse):
    answers = game.answer_key(board, pin)
    decision, routes = model.compare(game, board, answers, forecasts, reverse=reverse)
    papers = payload(routes)
    marks = {k: game.files.digest(raw) for k, raw in papers.items()}
    for name, raw in papers.items():
        score = game.score(board, answers, raw)
        if any(score[group] != row["players"][name] for group, row in decision["groups"].items()):
            raise ValueError("Different submitted path score")
    return decision, routes, marks


def put(path, value, write):
    data = signs.p.encode(value)
    if len(data) > LIMIT or path.is_symlink() or path.exists() == write:
        raise ValueError("Use a fresh path to record or an existing file to check")
    if write:
        with path.open("xb") as handle:
            handle.write(data)
    if not path.is_file() or path.stat().st_size != len(data) or path.read_bytes() != data:
        raise ValueError("Different " + str(path))
    return digest(path)


def archive(routes, write):
    data = signs.p.encode(routes)
    if len(data) > LIMIT or PATHS.is_symlink() or PATHS.exists() == write:
        raise ValueError("Unexpected path records")
    if write:
        with PATHS.open("xb") as handle:
            handle.write(gzip.compress(data, compresslevel=6, mtime=0))
    if not PATHS.is_file() or PATHS.stat().st_size > LIMIT:
        raise ValueError("Oversized path archive")
    with gzip.open(PATHS, "rb") as stream:
        if stream.read(LIMIT + 1) != data:
            raise ValueError("Changed paths")
    return digest(PATHS)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("plan", "forecast", "grade"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--plan")
    ap.add_argument("--predictions")
    ap.add_argument("--forecasts")
    ap.add_argument("--forces")
    ap.add_argument("--export", type=Path)
    args = ap.parse_args(argv)
    stage = args.stage
    for k, v in (
        (stage != "plan", (args.plan, args.predictions)),
        (stage == "grade", (args.forecasts, args.forces)),
    ):
        if any(bool(x) != k for x in v):
            ap.error(
                "Plan takes no pins, forecast needs the plan and predictions, grade needs all four"
            )
    if args.export and (stage != "grade" or args.write):
        ap.error("Export only after verifying the grades")
    board, report = registration()
    plan = put(PLAN, report, stage == "plan" and args.write)
    if stage == "plan":
        print(plan, report["catalog"], sum(q["paths"] for q in report["groups"].values()))
        return
    if args.plan != plan:
        raise ValueError("Pin the Cut Walk graph")
    values = frozen(board, plan, args.predictions)
    fore = put(FORECAST, values, stage == "forecast" and args.write)
    if stage == "forecast":
        print(fore, len(values["matrix"]), len(values["ranks"]))
        return
    if fore != args.forecasts:
        raise ValueError("Pin the forecast table before opening test records")
    if args.write and (REPORT.is_symlink() or REPORT.exists()):
        raise ValueError("Do not replace a prior grade")
    decision, routes, marks = tournament(board, values, args.forces, reverse=not args.write)
    result = dict(
        version="cut-walk-results-1",
        protocol=PROTOCOL,
        plan=plan,
        forecasts=fore,
        forces=args.forces,
        paths=archive(routes, args.write),
        submissions=marks,
        decision=decision,
    )
    pin = put(REPORT, result, args.write)
    print(pin, decision["primary"])
    if args.export:
        game.files.write_new(args.export, {k + ".jsonl": v for k, v in payload(routes).items()})


if __name__ == "__main__":
    main()
