"""Compare locked single choices and five-probe searches with no repeated long trials."""

from __future__ import annotations

import argparse
from pathlib import Path

import disjoint_choices as choices
import numpy as np
import probe_results as referee

from atompile.fetch import digest
from nanollm.gears import disjoint as dj
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_metrics as tm

work = choices.work
OUTPUT = "disjoint-results.json"


def score(game, answers, record, cfg):
    allowed = dj.mask(game.questions)
    p = tm.Panel.create(game, cfg["bootstrap"])
    players = {}
    for name, moves in sorted(answers.items()):
        if not allowed[tm.choices(game, moves)].all():
            raise ValueError("A policy used a forbidden placement")
        players[name] = p.summary(moves)

    def contrast(a, b):
        return dict(left=a, right=b, **p.compare(answers[a], answers[b]))

    details = {}
    rows = np.arange(len(game))
    for name, history in record["search"].items():
        proposals = np.array([[ta.CODES.index(k) for k in row[:-1]] for row in history])
        reward = game.delivery[rows[:, None], proposals].mean(-1)
        best = proposals[rows, reward.argmax(-1)]
        picked = answers[name]
        if (reward.max(-1) < game.delivery[rows, picked].mean(-1)).any():
            raise ValueError("Score exceeds the best tested score")
        can_pass = game.passed[rows[:, None], proposals].all(-1).any(-1)
        details[name] = dict(
            possible=int(can_pass.sum()),
            oracle=p.summary(best),
            missed_delivery=p.compare(best, picked, interval=False)["delivery"],
            change_from_opening=p.compare(picked, proposals[:, 0], interval=False)["delivery"],
        )
    comparisons = {key: contrast(*cfg[key]["primary"]) for key in ("single", "search")}
    others = [("full.league", b) for b in cfg["single"]["controls"]] + [
        (name, name.replace(".adaptive", ".fixed"))
        for name in sorted(details)
        if name.endswith(".adaptive") and name != cfg["search"]["primary"][0]
    ]
    return dict(
        requests=len(game),
        settings=int(allowed.sum() * game.delivery.shape[-1]),
        resampling=cfg["bootstrap"],
        attainable=tm.baseline(game, allowed=allowed),
        primary=comparisons,
        players=players,
        search=details,
        secondary=[contrast(*pair) for pair in others],
    )


def verify(reports, cfg, rows):
    """Validate the frozen decision file before loading a single long outcome."""
    file = reports / choices.OUTPUT
    data = work.read(file)
    answers = choices.validate(rows, cfg, data)
    if (
        data["script"] != digest(Path(choices.__file__))
        or data["selection"] != digest(Path(dj.__file__))
        or data["weights"]
        != {
            k: dj.models.POLICIES[k]
            for k in ("short-sft", "short-league", "full-sft", "full-league")
        }
        or data["fits"]
        != {k: digest(reports / k) for k in (*choices.fit.FITS.values(), "probe-fits.json")}
    ):
        raise ValueError("Inconsistent frozen submissions")
    return data, answers


def run(a):
    cfg = choices.design.settings()
    panel = dj.questions()
    data, answers = verify(a.reports, cfg, panel)
    source = work.Source(cache=a.cache, reports=a.reports)
    game = dj.subset(referee.game_for(tuple(dj.exam.questions()), source), panel)
    result = dict(
        submissions=digest(a.reports / choices.OUTPUT),
        test=digest(a.reports / "full-test.json"),
        script=digest(Path(__file__)),
        metrics=digest(Path(tm.__file__)),
        **score(game, answers, data, cfg),
    )
    target = a.dest or a.reports / OUTPUT
    work.save(target, result)
    print(result["settings"], len(answers), digest(target))
    for item in result["primary"].values():
        print(item["left"], item["right"], item["delivery"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=work.CACHE)
    parser.add_argument("--reports", type=Path, default=work.REPORTS)
    parser.add_argument("--dest", type=Path)
    run(parser.parse_args())
