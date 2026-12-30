"""Open signed test panels only after verifying the frozen Pair Trial decisions."""

from __future__ import annotations

from pathlib import Path

from atompile import pair_results as s
from atompile.fetch import digest

from . import pair_trial_players as players

b, data = players.b, players.f.labels
OUT = Path("reports/pair-trial-results.json")
DETAIL = Path("reports/pair-trial-results.json.gz")


def grade(pin, labels, root, verify, reserve):
    from . import cache

    note, probs, obs = players.locked(pin, labels)
    cache.budget(OUT.parent, reserve, 13_000_000)
    picks = note["picks"]
    tables = data.settings()["dataset"]
    if root is None:
        if not verify:
            raise ValueError("Require signed panels for a first score")
        rows = b.restore(DETAIL)
    else:
        db = data.h.evidence(root, sha256=tables)
        rows = [
            s.measure(i, p, values, picks) for i, p, values in data.measurements(db, "test", verify)
        ]
        rows.sort(key=lambda x: x["id"])
    results = s.grade(rows, obs, b.t.excluded(), picks, probs)
    key = b.seal(rows, DETAIL, verify)
    meta = dict(
        version="pair-trial-results-1",
        protocol=data.PIN,
        dataset=tables,
        choices=pin,
        training=note["training"],
        models=note["models"],
        logits=note["payload"],
        source={**players.source(), **b.a.modules(s, players), __name__: digest(Path(__file__))},
    )
    b.sweep.record(OUT, dict(**meta, raw=key, results=results), verify)
    return digest(OUT)
