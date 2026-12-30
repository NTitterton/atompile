"""Record the complete stationary duty-cycle optima, or verify in reverse tooth order."""

from __future__ import annotations

import argparse
from pathlib import Path

from nanollm.workshop import direction_archive as d

CROSS = Path("reports/direction-changes.json")


def compare(reverse):
    s = d.source
    cfg = d.pick.config()
    task = (s.tables(cfg["angular"]), s.blocked())
    spans = d.changes(task, reverse)
    draws = {}
    for word in sorted({r[k] for r in spans for k in ("word", "left_word", "right_word")}):
        if not s.p.eligible(word):
            raise ValueError("Ineligible design")
        _, drawing = s.p.assembly(word)
        if drawing["mass_mDa"] != d.a.m.MASS:
            raise ValueError("Unexpected mass")
        detail = d.api.evaluate(task, word)
        draws[word] = dict(
            positive_squared=detail["positive"]["squared_ticks"],
            negative_squared=detail["negative"]["squared_ticks"],
            drawing=drawing,
        )
    for span in spans:
        if any(draws[span["word"]][k] != span[k] for k in ("positive_squared", "negative_squared")):
            raise ValueError("Changed direct loss")
    earlier = s.picks(cfg["original"])
    if any(d.api.selection(spans, k, 50) != earlier["roles"][f"s256-p{k}"] for k in (1, 16)):
        raise ValueError("Different equal-share optimum")
    return dict(
        version="direction-changes-1",
        rules=d.pick.SPEC,
        library=cfg["angular"],
        plans=cfg["original"],
        roster=draws,
        changes=spans,
        runner=d.digest(Path(__file__)),
        software=d.a.modules(d.api, d.api.q, d.api.q.ring, s, d),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["record", "verify"])
    cli.add_argument("--reserve-gb", type=float, default=10)
    args = cli.parse_args()
    verify = args.mode == "verify"
    data = compare(verify)
    if not verify:
        d.a.m.f.budget(CROSS.parent, args.reserve_gb, 2_000_000)
    d.source.s.record(CROSS, data, verify)
    print(len(data["roster"]), len(data["changes"]), d.digest(CROSS))
