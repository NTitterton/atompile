"""Apply the original five-angle twist test to the recorded material swaps."""

import argparse
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears import stationary
from nanollm.lammps import Simulator

if __package__:
    from . import check_topology as previous
    from . import swap_body as search
else:
    import check_topology as previous
    import swap_body as search

PIN = "7e65ad235560ffd9cb1b75d3014a32ab8d1f08cf9ea0659646e8ba9fa5aafa21"
s = search.s
test = previous.test


def fixed():
    cfg = s.settings()
    picked = test.screen.read(search.PICK, PIN)
    if any(picked[k] != v for k, v in search.header().items()):
        raise ValueError("Changed exchange search")
    prior = test.screen.read(Path(cfg["measurements"]), cfg["measured_sha256"])
    base = previous.run(None, prior)
    reference = previous.selection()
    if set(picked["selection"]) != set(map(str, cfg["seeds"])):
        raise ValueError("Different trials")
    return reference, base, picked


def difference(before, after):
    if before["mass"] != after["mass"]:
        raise ValueError("Unequal mass")
    if "measured" not in before or "measured" not in after:
        return None
    return dict(
        predicted=after["predicted"] - before["predicted"],
        measured=[b - a for a, b in zip(before["measured"], after["measured"], strict=True)],
    )


def trial(part, key, common, library, engine, stored):
    fields = test.initial.fixture(part)
    if common != test.supports(fields):
        raise ValueError("Different clamps")
    _, _, _, hub, rim = fields
    records = test.evaluate(engine, library, fields) if stored is None else stored["trials"]
    return dict(
        carbon_sha256=key,
        hub=int(hub.sum()),
        rim=int(rim.sum()),
        free=int((~(hub | rim)).sum()),
        trials=records,
        stiffness=test.assess(records),
    )


def run(library, stored=None):
    reference, prior, picked = fixed()
    cfg = s.settings()
    _, _, baseline, _ = test.frozen()
    control = baseline["reference"]["stiffness"]
    common = test.supports(test.initial.fixture(s.p.c.stock()[1].base))
    engine = None
    if stored is None:
        if digest(library) != prior["library"]:
            raise ValueError("Different library")
        engine = Simulator.local()
    material = {}
    comparisons = {}
    for seed in cfg["seeds"]:
        tag = str(seed)
        pair = picked["selection"][tag]
        if list(pair) != cfg["ordering"]:
            raise ValueError("Wrong methods")
        start = prior["decisions"][cfg["arm"]][tag]
        results = {}
        for policy, q in pair.items():
            if q["seed"] != seed or q["policy"] != policy:
                raise ValueError("Changed drawing order")
            _, part = s.recover(q)
            key = q["carbon_sha256"]
            if key not in material and key not in prior["measurements"]:
                print("drawing", seed, policy, flush=True)
                saved = None if stored is None else stored["measurements"][key]
                if stored is not None and not isinstance(saved, dict):
                    raise ValueError("Missing trials")
                material[key] = trial(part, key, common, library, engine, saved)
            record = material[key] if key in material else prior["measurements"][key]
            desc = dict(
                carbon_sha256=key, pair_mDa=q["pair_mDa"], proxy=dict(score_A2=q["score_A2"])
            )
            results[policy] = previous.decision(desc, record, reference, control)
        comparisons[tag] = dict(
            initial=start,
            results=results,
            changes={k: difference(start, q) for k, q in results.items()},
            local_minus_random=difference(results["random"], results["local"]),
        )
    result = dict(
        version="swap-twist-v1",
        measurements=material,
        paired=comparisons,
        selection=PIN,
        previous=cfg["measured_sha256"],
        reference=prior["original"],
        criteria=prior["retention"],
        script=digest(Path(__file__)),
        analysis=digest(Path(previous.__file__)),
        evaluation=digest(Path(test.__file__)),
        CH_airebo=prior["CH_airebo"],
        engine=prior["engine"],
        library=prior["library"],
        force_target_eV_A=test.refine.TARGET,
    )
    if stored is not None and s.p.c.encode(stored) != s.p.c.encode(result):
        raise ValueError("Different report")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=stationary.SHARED)
    m = p.add_mutually_exclusive_group(required=True)
    for op in ("record", "check", "verify"):
        m.add_argument("--" + op, type=Path)
    a = p.parse_args()
    if a.record and a.record.exists():
        p.error("Choose a new output")
    doc = run(a.library, json.loads(a.check.read_bytes()) if a.check else None)
    if a.record:
        with a.record.open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    elif a.verify and s.p.c.encode(doc) != s.p.c.encode(json.loads(a.verify.read_bytes())):
        raise ValueError("Different atomistic evaluation")
    print(doc["version"], len(doc["measurements"]), "new drawings")


if __name__ == "__main__":
    main()
