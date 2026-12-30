"""Enumerate and nominate at nominal spacing before shifting the angle grid."""

from __future__ import annotations

from pathlib import Path

from atompile import reversible_teeth as r
from atompile.fetch import digest

from . import angle_search as old

RULES = Path("configs/reversible-teeth.json")
SPEC = "68335e77cd0933043b739ee07a202008790e79c60a0567b408ef69bf6d21d490"
PLAN = Path("reports/reversible-teeth-plan.json")
LIST = Path("reports/reversible-teeth-list.json.gz")


def config():
    d = old.s.verify_file(RULES, SPEC)
    if (
        d["positive_percent"] != list(map(list, r.MIXES.values()))
        or tuple(d["setting_mA"]) != old.game.PILOT
        or tuple(d["loads_pN_nm"]) != r.q.LEVELS[:2]
        or d["reference"] != r.REFERENCE
        or d["move_mA"] != [0, -50, 50]
    ):
        raise ValueError("Different challenge")
    return d


def drawings(rows, outcome):
    roles = {"reference": r.REFERENCE}
    roles.update({k: v["challenger"]["word"] for k, v in outcome["leaders"].items()})
    details = {}
    for word in sorted(set(roles.values())):
        mesh, description = old.p.assembly(word)
        if not old.p.eligible(word) or description["mass_mDa"] != old.a.m.MASS or mesh.ratio != 0.5:
            raise ValueError("Ineligible complete gear")
        readings = r.q.at(rows, word)
        loss = [sum(x * x for x in seq) for seq in zip(*readings, strict=True)]
        for k, choice in roles.items():
            if word != choice:
                continue
            expected = (
                outcome["reference"]
                if k == "reference"
                else outcome["leaders"][k]["challenger"]["squared_ticks"]
            )
            if loss != expected:
                raise ValueError("Changed losses on individual angles")
        details[word] = description
    return roles, details


def choose(verify, reserve):
    d = config()
    old_picks = old.picks(d["original"])
    rows = old.tables(d["angular"])
    excluded = old.blocked()
    if len(excluded) != d["allowed_drift_exclusions"] or len(rows) != r.q.SIZE:
        raise ValueError("Unexpected assignments or settings")
    data, summary = r.search(rows, excluded, 5 if verify else 0)
    roles, details = drawings(rows, summary)
    if (
        roles["reference"] != old_picks["roles"]["s256-p1"]
        or summary["leaders"]["equal"]["winner"] != old_picks["roles"]["s256-p16"]
    ):
        raise ValueError("Previous pooled optimum did not reproduce")
    info = old.write(data, LIST, verify, reserve, 50_000_000)
    return dict(
        version="reversible-selection-1",
        spec=SPEC,
        angular=d["angular"],
        original=d["original"],
        source=source(),
        candidates=info,
        summary=summary,
        roles=roles,
        drawings=details,
    )


def source():
    modules = (Path(__file__), Path(r.__file__), Path(r.tc.__file__), Path(r.q.__file__))
    return {p.name: digest(p) for p in modules}


def nominations(pin):
    d = config()
    plan = old.s.verify_file(PLAN, pin)
    if (
        plan["spec"] != SPEC
        or plan["angular"] != d["angular"]
        or plan["original"] != d["original"]
        or plan["source"] != source()
        or plan["candidates"]["sha256"] != digest(LIST)
        or set(plan["roles"].values()) != set(plan["drawings"])
        or set(plan["roles"]) != set(r.MIXES) | {"reference"}
    ):
        raise ValueError("Changed selections")
    return plan
