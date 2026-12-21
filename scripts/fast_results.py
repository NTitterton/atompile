"""Grade the fast policies against the corresponding static policies and direct motions."""

from __future__ import annotations

import argparse
from pathlib import Path

import cycle_trials as records
import fast_errors as audit
import fast_inputs as inputs
import fast_tables as tables
import field_records as static
import numpy as np
import turn_results as scoring

from atompile.fetch import digest
from nanollm.gears import fast_picker as pick
from nanollm.gears import turn_metrics as tm
from nanollm.gears.tournament import fingerprint

panel = static.panel
store = static.store


def names():
    arms = ["interpolated"]
    cfg = panel.read(tables.CONFIG.with_name("placement-coordinates.json"))
    for arm in pick.VARIANTS:
        for step in cfg["steps"]:
            key = f"{arm}.{step}"
            arms.extend([*(f"{key}.{seed}" for seed in cfg["seeds"]), key])
    return arms


def verify(root, rows):
    """Bind every decision to previous choices before the late outcomes are loaded."""
    doc = panel.read(root / "fast-choices.json")
    signals = panel.read(root / inputs.NAME)
    menu = signals["interpolated"]
    controls = static.read(root, "full")
    if (
        doc["protocol"] != tables.PIN
        or doc["code"]["fast_choices.py"] != digest(Path(__file__).with_name("fast_choices.py"))
        or doc["fits"] != digest(root / "fast-fits.json")
        or doc["controls"] != digest(root / "field-full.json")
        or doc["estimates"] != digest(root / inputs.NAME)
        or doc["policies"] != names()
        or signals["table"] != digest(tables.DEST)
        or signals["estimates"] != digest(tables.RECEIPT)
        or signals["script"] != digest(Path(inputs.__file__))
    ):
        raise ValueError("Unmatched estimation or policy record")
    text = records.read(root / "fast-choices.csv.gz", doc["choices"])
    items = list(records.rows(text))
    columns = {"id", "role", *names()}
    groups = {}
    for role in ("validation", "test"):
        block = [r for r in items if r["role"] == role]
        ids = [r["id"] for r in block]
        if (
            doc["order"][role] != fingerprint(ids)
            or ids != list(menu[role])
            or ids != [r["id"] for r in controls[role]]
            or any(set(r) != columns or r["interpolated"] != menu[role][r["id"]] for r in block)
            or any(
                c not in tables.fe.ta.CODES
                for r in block
                for key, c in r.items()
                if key not in ("role", "id")
            )
        ):
            raise ValueError("Changed analytical prediction or trained player")
        groups[role] = block
    if items != groups["validation"] + groups["test"]:
        raise ValueError("Wrong order of decision rows")
    selected = {k: tm.picks(rows, {r["id"]: r[k] for r in groups["test"]}) for k in doc["policies"]}
    for k in ("field.league", "contact.league"):
        selected[k] = tm.picks(rows, {r["id"]: r[k] for r in controls["test"]})
    return selected


def run(a):
    cfg = tables.settings()
    menu = static.dj.exam.questions()
    chosen = verify(a.reports, menu)
    grid = tables.read()
    requests = [tables.fe.encoding.parse(r["prompt"]) for r in menu]
    passes, estimate = grid.predict(requests)
    if not np.array_equal(chosen["interpolated"], grid.choose(requests)):
        raise ValueError("Different fast estimates")
    rows, mask, _, _, _, _, direct, work, t = scoring.test_data(a)
    if tuple(menu) != rows:
        raise ValueError("Different test order")
    failures = scoring.assess_failures(rows, direct, t)
    methods = {k: v for k, v in chosen.items() if k.count(".") <= 1}
    protocol = store.settings()["selection"]
    panels = {}
    for key, idx in [("reserved", np.flatnonzero(mask)), ("all", np.arange(len(menu)))]:
        result = scoring.panel_scores(
            rows,
            direct,
            idx,
            methods,
            [cfg["primary"], *cfg["secondary"]],
            work,
            protocol,
            reasons=failures,
        )
        game = scoring.subset(rows, direct, idx)
        result["seeds"] = {
            k: scoring.compact(game, v[idx]) for k, v in chosen.items() if k not in methods
        }
        result["approximation"] = audit.overview(
            [q["mesh"] for q in game.questions],
            passes[idx],
            estimate[idx],
            game.passed,
            game.delivery,
        )
        panels[key] = result
        print(key, result["paired"][0]["delivery"], flush=True)
    report = dict(
        configuration=tables.PIN,
        choices=digest(a.reports / "fast-choices.json"),
        test=digest(a.reports / "full-test.json"),
        primary=cfg["primary"],
        metrics={
            Path(p).name: digest(Path(p))
            for p in (__file__, audit.__file__, scoring.__file__, tm.__file__)
        },
        results=panels,
    )
    panel.source.write_once(a.dest, report)
    print(digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=store.menu.REPORTS)
    p.add_argument("--dest", type=Path, default=store.menu.REPORTS / "fast-evaluation.json")
    run(p.parse_args())
