"""Join physical receipts to the published decisions and compare without choosing again."""

from __future__ import annotations

import json
from pathlib import Path

from atompile import rebuild_results as results
from atompile import shim_game, shim_results
from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

from . import rebuild as r
from . import rebuild_inputs as inputs


def sources():
    modules = (r, inputs, inputs.game, results, shim_game, shim_results)
    return {
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
        __name__: digest(Path(__file__)),
    }


def player_rows(screens, proposals, retention):
    """A single row per proposal. Repeats have no opportunity to answer again."""
    expected = {results.key(p, s) for p, s in results.KEYS}
    for variant in results.MODES:
        raw = proposals[variant]
        if (
            set(raw["logits"]) != expected
            or set(raw["choices"]) != expected
            or any(len(z) != len(screens) for z in raw["logits"].values())
        ):
            raise ValueError("Incomplete player table")
    for i, row in enumerate(screens):
        for variant, p, seed in results.coordinates():
            key = results.key(p, seed)
            tester = p == "tester"
            control = p in inputs.game.METHODS
            scores = proposals[variant]
            j = proposals["controls"][p][i] if control else scores["choices"][key][i]
            kept = None if tester else retention["installed"][variant][key][i]
            yield dict(
                id=row["id"],
                variant=variant,
                policy=p,
                seed=seed,
                role="tester" if tester else "designer",
                action=j,
                symbol=(r.shims.STARTS if tester else r.shims.CODES)[j],
                installed=kept,
                candidate=None if tester else row["candidate"][kept],
                retry=not all(row["feedback"]),
                logits=None if control else scores["logits"][key][i],
            )


def grade_panels(root, screens, *, emit=None):
    groups = {"screen": screens}
    stamps = {}
    for panel in r.GRADES:
        record, labels = inputs.readings(root, panel, emit=emit)
        stamps[panel] = record
        groups[panel] = [
            inputs.game_row(panel, i, x, dict(passed=screens[i]["feedback"]), row)
            for i, (x, row) in enumerate(zip(r.sites()[panel], labels, strict=True))
        ]
    results.validate_panels(groups)
    return groups, stamps


def locked_choices(screens, training, proposals, retention):
    """Check the immutable raw logits, the training controls and the two-score gate."""
    expected = r.settings()["bootstrap"]
    if (
        expected
        != dict(
            seed=results.BOOTSTRAP,
            draws=8192,
            percentiles=[5, 95],
            unit="installation with every policy, direction, seed and repeat",
        )
        or tuple(r.shims.settings()["fit"]["seeds"]) != results.SEEDS
    ):
        raise ValueError("Different analysis seeds or sampling plan")
    if retention != inputs.seal(screens, proposals) or proposals["unchanged_feedback"] != [
        i for i, row in enumerate(screens) if row["feedback"] == inputs.game.swap(row["feedback"])
    ]:
        raise ValueError("Changed deployment or feedback")
    records = list(player_rows(screens, proposals, retention))
    players = results.read_decisions(screens, records)
    results.check_rules(training, screens, players)
    return players, records


def measure(root, seal, *, original=shim_game.DIRECTORY, emit=None):
    r.authorize("test", seal)
    training = inputs.training(root, original)
    models = json.loads(r.FIT.read_bytes())
    if models["run"]["games"] != fingerprint(training):
        raise ValueError("Changed training records")
    proposals = json.loads(r.CHOICES.read_bytes())
    retention = json.loads(r.FINAL.read_bytes())
    screens = inputs.screened(root)
    players, decisions = locked_choices(screens, training, proposals, retention)
    groups, receipts = grade_panels(root, screens, emit=emit)
    summary = results.report(groups, players)
    if summary["panels"]["screen"]["policy_starts"] != retention["launches"] or any(
        summary["panels"][p]["distinct_starts"] != receipts[p]["launches"] for p in r.GRADES
    ):
        raise ValueError("Different number of physical launches")
    out = dict(
        **inputs.proposed(),
        choices=digest(r.CHOICES),
        screen=digest(r.SCREEN),
        retention=seal,
        sources=sources(),
        grades=receipts,
        ledger=dict(
            training=fingerprint(training),
            games=fingerprint(groups),
            decisions=fingerprint(decisions),
        ),
        **summary,
    )
    return out, training, groups, decisions
