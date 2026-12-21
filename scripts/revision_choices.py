"""Select from each sequence of five short simulations before reading any cycle results."""

from __future__ import annotations

import argparse
from pathlib import Path

import revision_transfer as study

from atompile.fetch import digest
from nanollm.gears import cycle_picker as policy
from nanollm.gears.screen import Ranker
from nanollm.gears.tournament import fingerprint

SEAL = "revision-choices.json"


def select(data, features, linear, duel):
    result = {}
    for r in data["requests"]:
        key = r["id"]
        chosen = {"opening": r["opening"]}
        for k, entry in r["lists"].items():
            codes = entry["actions"]
            x = {c: features[key][c] for c in codes}
            chosen[k + ".original"] = entry["move"]
            chosen[k + ".linear"] = linear.choose(codes, x)["learned"]
            chosen[k + ".duel"] = duel.choose_screen(codes, x).code
        if key in result or len(chosen) != 19:
            raise ValueError("Missing choices or duplicate prompt")
        result[key] = chosen
    return result


def predict(folder, weights):
    data, features = study.recover(folder)
    exported = study.panel.read(folder / "league-export.json")
    pin = exported["policies"]["screen"]["sha256"]
    fits = study.panel.read(folder / "league-fits.json")
    if (
        fits["context"] != exported["context"]
        or digest(folder / "league-fits.json") != exported["fits"]
        or exported["inputs"] != data["settings"]["backbone"]
        or exported["seeds"] != list(policy.SEEDS)
        or fits["plan"]["config"] != data["settings"]["parent_scripts"]["cycle-league"]
    ):
        raise ValueError("Different policy selection or training data")
    model = policy.CyclePicker.open(
        weights / "cycle-screen.safetensors", branch="screen", sha256=pin
    )
    initial = study.panel.read(folder / study.portfolio.SEAL)["weights"]
    picked = select(data, features, Ranker.from_dict(initial), model)
    return dict(
        panel=fingerprint(data),
        policy=pin,
        export=digest(folder / "league-export.json"),
        choices=picked,
        sha256=fingerprint(picked),
    )


def verify(folder, weights):
    record = study.panel.read(folder / SEAL)
    if predict(folder, weights) != record:
        raise ValueError("Different proposals or policy decisions")
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not a.verify:
        study.panel.source.write_once(a.reports / SEAL, predict(a.reports, a.weights))
    result = verify(a.reports, a.weights)
    print(
        result["sha256"],
        len(result["choices"]),
        "requests",
        sum(map(len, result["choices"].values())),
        "frozen decisions",
    )
