"""One request, a ranked shortlist and optional independent LAMMPS verification."""

import json
from dataclasses import asdict
from pathlib import Path

from .catalog import shafts
from .game import Brief, score
from .lammps import Simulator, scan
from .mechanics import metrics
from .policy import Policy, propose


def design(brief: Brief, model: Path, count: int, output: Path | None, verify=False, fresh=False):
    if brief.shaft not in set(shafts()) or not 1 <= brief.load_nn <= 8:
        raise ValueError("Expected A5x17…A18x17 or Z8x11…Z31x11 and 1–8 nN")
    if not 1 <= count <= 20:
        raise ValueError("Request between 1 and 20 proposals")
    policy = Policy.load(model)
    top = propose(policy, brief, count, fresh=fresh)
    proposals = []
    scans = {}
    sim = Simulator.local() if verify else None
    for rank, proposal in enumerate(top, 1):
        b = proposal.design
        record = {
            "rank": rank,
            "id": b.key,
            "sleeve_atoms": b.sleeve.size,
            "gap_angstrom": b.gap,
            **{k: v for k, v in asdict(proposal).items() if k != "design"},
        }
        if sim:
            scans[b.key] = scan(sim, b)
            actual = metrics(scans[b.key])
            record["measured"] = {**asdict(actual), **asdict(score(brief, b, actual))}
        proposals.append(record)
    winner = proposals[0]
    if verify:
        supported = [r for r in proposals if r["measured"]["feasible"]]
        winner = min(supported, key=lambda r: r["measured"]["cost"], default=None)
    result = {
        "shaft": brief.shaft.key,
        "load_nn": brief.load_nn,
        "goal": brief.goal,
        "fresh": fresh,
        "checkpoint": model.name,
        "checked_in_lammps": verify,
        "selected": winner["id"] if winner else None,
        "proposals": proposals,
    }
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        for proposal in top:
            proposal.design.write_xyz(output / (proposal.design.key + ".xyz"))
        if verify and winner:
            from .viewer import write_viewer

            b = next(p.design for p in top if p.design.key == winner["id"])
            write_viewer(output / "bearing.html", b, scans[b.key])
        (output / "design.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
