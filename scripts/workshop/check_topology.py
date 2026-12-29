"""Check every preselected H16 topology at five angles with the same AIREBO build."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nanollm.gears import stationary
from nanollm.lammps import Simulator
from nanollm.workshop import body_cuts as c
from nanollm.workshop import body_topology as t

if __package__:
    from . import check_bodies as test
    from . import thin_body as search
else:
    import check_bodies as test
    import thin_body as search

PICK = Path("reports/body-topology.json")
PIN = "5b56c7df907c54c11a102dfdaeda36338bd2751bc624a31aa75db50a4dfa5f96"


def selection():
    prior = test.screen.read(PICK, PIN)
    if any(prior[k] != v for k, v in search.header().items()):
        raise ValueError("Changed selection code")
    return prior


def measure(doc, name, seed, common, path, engine, saved):
    q = doc["searches"][name][str(seed)]["choice"]
    if q is None:
        return None
    _, part = t.recover(doc, name, seed)
    fields = test.initial.fixture(part)
    if common != test.supports(fields):
        raise ValueError("Changed supports")
    _, _, _, hub, rim = fields
    trials = test.evaluate(engine, path, fields) if saved is None else saved["trials"]
    return dict(
        carbon_sha256=q["carbon_sha256"],
        hub=int(hub.sum()),
        rim=int(rim.sum()),
        free=int((~(hub | rim)).sum()),
        trials=trials,
        stiffness=test.assess(trials),
    )


def decision(q, measurement, doc, control):
    if q is None:
        if measurement is not None:
            raise ValueError("Unexpected measurement")
        return dict(status="missing")
    if measurement["carbon_sha256"] != q["carbon_sha256"] or not c.eligible(
        q["pair_mDa"], doc["reference"]["pair_mDa"]
    ):
        raise ValueError("Invalid candidate or mass")
    ratios = dict(
        mass=q["pair_mDa"] / doc["reference"]["pair_mDa"],
        predicted=q["proxy"]["score_A2"] / doc["proxy"]["score_A2"],
    )
    response = measurement["stiffness"]["final"]
    if not response or not all(s["valid"] for s in response):
        return dict(**ratios, status="unresolved")
    if not all(s["valid"] for s in control):
        raise ValueError("Unresolved baseline")
    if [s["half_width_deg"] for s in response] != [0.1, 0.2] or [
        s["half_width_deg"] for s in control
    ] != [0.1, 0.2]:
        raise ValueError("Different angles")
    fraction = [
        s["torque_eV_per_rad2"] / r["torque_eV_per_rad2"]
        for s, r in zip(response, control, strict=True)
    ]
    return dict(
        **ratios, status="met" if fraction[0] >= test.RETAIN else "below", measured=fraction
    )


def paired(decisions, seed):
    a, b = (decisions[k][str(seed)] for k in t.ARMS)
    if "measured" not in a or "measured" not in b:
        return None
    return dict(
        mass=b["mass"] - a["mass"],
        predicted=b["predicted"] - a["predicted"],
        measured=[y - x for x, y in zip(a["measured"], b["measured"], strict=True)],
    )


def run(path, saved=None):
    doc = selection()
    _, original, controls, prior = test.frozen()
    engine = None
    if saved is None:
        if test.initial.digest(path) != prior["library"]:
            raise ValueError("Different engine")
        engine = Simulator.local()
    fixture = test.initial.fixture(c.recover(original, "reference")[1])
    common = test.supports(fixture)
    measurements = {}
    decisions = {}
    for name in t.ARMS:
        decisions[name] = {}
        for seed in t.SEEDS:
            key = str(seed)
            choice = doc["searches"][name][key]["choice"]
            trial = None
            if choice is not None:
                sha = choice["carbon_sha256"]
                if sha not in measurements:
                    print("checking", name, seed, flush=True)
                    stored = None if saved is None else saved["measurements"][sha]
                    if saved is not None and not isinstance(stored, dict):
                        raise ValueError("Missing measurements")
                    measurements[sha] = measure(doc, name, seed, common, path, engine, stored)
                trial = measurements[sha]
            decisions[name][key] = decision(choice, trial, doc, controls["reference"]["stiffness"])
    out = dict(
        version="body-paths-twist-v1",
        selection=PIN,
        original=test.screen.KNOWN,
        engine=prior["lammps"],
        library=prior["library"],
        CH_airebo=prior["CH_airebo"],
        script=test.initial.digest(Path(__file__)),
        analysis=test.initial.digest(Path(test.__file__)),
        force_target_eV_A=test.refine.TARGET,
        retention=test.RETAIN,
        measurements=measurements,
        decisions=decisions,
        updated_minus_fixed={str(seed): paired(decisions, seed) for seed in t.SEEDS},
    )
    if saved is not None and c.encode(saved) != c.encode(out):
        raise ValueError("Different report")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=stationary.SHARED)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--record", type=Path)
    m.add_argument("--verify", type=Path)
    m.add_argument("--check", type=Path)
    args = p.parse_args()
    if args.record and args.record.exists():
        p.error("Choose an unused path")
    doc = run(args.library, None if not args.check else json.loads(args.check.read_bytes()))
    if args.verify and c.encode(doc) != c.encode(json.loads(args.verify.read_bytes())):
        raise ValueError("Different endpoints")
    if args.record:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
            f.write("\n")
    print(doc["version"], "recorded" if args.record else "checked")


if __name__ == "__main__":
    main()
