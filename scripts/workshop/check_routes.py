"""Certify two carbon path counts for every H16 in the load and release tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import bond_routes as reader
from atompile.fetch import digest
from nanollm.workshop import bond_routes as model

if __package__:
    from . import lighter_response as light
else:
    import lighter_response as light

c = light.rig
OUTPUT = Path("reports/bond-routes.json")
DOCUMENTS = {
    Path(
        "reports/compliance.json"
    ): "2eb72ec81d4d9db54ed1f4368c2e11d45c62b25ac667d3b1bc9baab4a24d2786",
    Path(
        "reports/lighter-response.json"
    ): "78d930c58a0e07c9015568e1d57ec429c6562f6eb0da97ded643408f1de8c1d9",
}


def records():
    ds = []
    for p, pin in DOCUMENTS.items():
        if digest(p) != pin:
            raise ValueError("Different compliance report")
        ds.append(json.loads(p.read_bytes()))
    cfg, plan = c.inputs()
    older, later = ds
    if older != c.report(cfg, plan, light.LIBRARY, older["readings"]):
        raise ValueError("Changed first trials")
    extras = light.plan()
    designs, mapping = light.drawings(extras)
    if later != light.report(cfg, extras, mapping, later["readings"]):
        raise ValueError("Changed second trials")
    for i, doc in enumerate(ds):
        for name, grade in doc["judgments"].items():
            rotor = designs[name] if i else c.f.fleet()[name].machine.follower
            mass = mapping[name]["pair_mDa"] if i else plan["drawings"][name]["mass_mDa"]
            yield name, rotor, mass, grade


def study(prior=None):
    cases = {}
    for name, rotor, mass, grade in records():
        atoms = rotor.atoms
        graph = reader.network(
            dict(atomic_numbers=atoms.numbers, positions_angstrom=atoms.xyz), rotor.bonds
        )
        verified = {}
        for kind in ("bonds", "sites"):
            trial = model.solve(graph, kind) if prior is None else prior["cases"][name][kind]
            reader.verify(graph, kind, trial)
            verified[kind] = trial
        if verified["sites"]["count"] > verified["bonds"]["count"]:
            raise ValueError("Site-disjoint paths must also be bond-disjoint")
        cases[name] = dict(
            signature=c.f.signature(rotor),
            pair_mDa=mass,
            hub=len(graph.hub),
            rim=len(graph.rim),
            links=len(graph.edges),
            status=grade["status"],
            deflection_mdeg=None if grade["invalid"] else grade["loaded_mdeg"],
            **verified,
        )
        print(
            name,
            verified["bonds"]["count"],
            verified["sites"]["count"],
            grade["status"],
            flush=True,
        )
    if len(cases) != 23:
        raise ValueError("Incomplete lineup")
    return dict(
        version="carbon-routes-1",
        measurements={str(k): v for k, v in DOCUMENTS.items()},
        solver=digest(Path(model.__file__)),
        verification=digest(Path(reader.__file__)),
        study=digest(Path(__file__)),
        cases=cases,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path, default=OUTPUT)
    g = p.add_mutually_exclusive_group(required=True)
    for k in ("record", "check", "verify"):
        g.add_argument("--" + k, action="store_true")
    options = p.parse_args()
    f = options.file
    if f.is_symlink() or options.record == f.exists():
        p.error("Record to a new file or check an existing result")
    saved = json.loads(f.read_bytes()) if options.check else None
    data = study(saved)
    if options.record:
        c.save(f, c.f.c.encode(data) + b"\n")
    elif c.f.c.encode(data) != c.f.c.encode(json.loads(f.read_bytes())):
        raise ValueError("Different certificate")
    print(digest(f))


if __name__ == "__main__":
    main()
