"""Build the offline gallery from the archived drawings, never from a rendered image."""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.workshop import new_wheels

if __package__:
    from . import crossed_gears as gears
else:
    import crossed_gears as gears

service = gears.service
CAD = (
    "https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3"
)
SOURCES = {
    "configs/service-motion.json": service.PIN,
    "configs/crossed-gears.json": gears.PIN,
    "reports/service-loads.json": "3dbf5a7fbbdee93cea0ba767eb64ab6ae5b222ab664fd4c574808a44400f9272",
    "reports/crossed-gears-plan.json": "317b2dad4c3cc8813e2cf913ab4c07f9e2c6ace6f35105c3d546455fa08f1fa1",
    "reports/crossed-loads.json": "5aebfb031aff19a4d73960a3f496efdb0d92de8098d3b8c4259350407de25ff9",
    "reports/new-wheels.json": "07f16e06f2e30ffacf20df61e6e5e914eaffe4078131636c19918975f4983580",
}
NOTICE = Path("third_party/Diamond_Machine_Parts.LICENSE")
OUT = Path("site/machines.js")
PREFIX = "window.nanoGallery = "
ANGLE_IDS = {f"{i}{i + 4}{sign}" for i in range(4) for sign in ("+", "-")}


def table(data):
    cases = data["directions"]
    torque = data["nominal_pN_nm"]
    counts = sum(q["passed"] for q in cases.values())
    if (
        torque not in (875, 1070, 1265)
        or cases.keys() != ANGLE_IDS
        or data["valid"] != sum(q["valid"] for q in cases.values())
        or any(
            q["valid"] != (data["zero"] == "resolved" and q["status"] == "resolved")
            for q in cases.values()
        )
        or data["successes"] != counts
        or data["passed"] != (counts == 8)
        or any(row["load"] != torque * (1 if k.endswith("+") else -1) for k, row in cases.items())
    ):
        raise ValueError("Unexpected static archive")
    return dict(
        nominal_pN_nm=torque,
        successes=counts,
        zero=data["zero"],
        cases={
            key: {
                field: q[field]
                for field in (
                    "status",
                    "valid",
                    "passed",
                    "along_mdeg",
                    "actual_pN_nm",
                    "returns",
                    "back",
                )
            }
            for key, q in cases.items()
        },
    )


def read(path):
    p = Path(path)
    if p.is_symlink() or digest(p) != SOURCES[path]:
        raise ValueError(f"Different gallery input {p.name}")
    return json.loads(p.read_bytes())


def pack(array, kind):
    a = np.ascontiguousarray(array, dtype=kind)
    if not np.array_equal(a, array):
        raise ValueError("Lossy gallery array")
    return base64.b64encode(a.tobytes()).decode("ascii")


def part(sites, xyz, z, edges):
    """Index equal binary64 triples and elements once. Bonds stay local, in CAD order."""
    n = len(z)
    if not (
        0 < n < 65536
        and z.shape == (n,)
        and xyz.shape == (n, 3)
        and np.isfinite(xyz).all()
        and np.isin(z, (1, 6)).all()
        and edges.ndim == 2
        and edges.shape[1] == 2
        and edges.size
        and np.issubdtype(edges.dtype, np.integer)
        and np.all((edges >= 0) & (edges < n))
        and np.all(edges[:, 0] != edges[:, 1])
    ):
        raise ValueError("Unexpected geometry")
    ids = []
    for atom, position in zip(z, np.ascontiguousarray(xyz, dtype="<f8"), strict=True):
        key = (int(atom), position.tobytes())
        ids.append(sites.setdefault(key, len(sites)))
    if len(set(ids)) != n or len(sites) > 65536:
        raise ValueError("Repeated atom or exhausted site index")
    return dict(
        atoms=n,
        carbon=int(np.count_nonzero(z == 6)),
        mass_mDa=int(np.where(z == 1, 1008, 12011).sum()),
        indices=pack(ids, "<u2"),
        bonds=pack(edges, "<u2"),
        edges=len(edges),
    )


def inventory():
    """12 original trials, 6 crossed drawings and the first eligible parent per new family."""
    cfg = read("configs/service-motion.json")
    service_rows = read("reports/service-loads.json")["bodies"]
    work = service.prepare(False)
    for name, mesh in work.meshes.items():
        source = cfg["drawings"][name]
        body = service_rows[source["key"]]
        if body["mass_mDa"] != source["mass_mDa"]:
            raise ValueError("Incorrect static join")
        yield (
            name,
            mesh,
            dict(
                study="service-loads",
                key=source["key"],
                teeth="963",
                mass_mDa=source["mass_mDa"],
                static=[table(body["levels"][k]) for k in ("low", "middle", "high")],
            ),
        )
    crossed = read("configs/crossed-gears.json")
    _, _, drawings, meshes = gears.inputs(False)
    plan = read("reports/crossed-gears-plan.json")
    results = read("reports/crossed-loads.json")
    if (
        drawings != plan["drawings"]
        or results["plan"] != SOURCES["reports/crossed-gears-plan.json"]
        or cfg["settings"] != crossed["settings"]
        or plan["positions"][0] != [0, 5, 5]
    ):
        raise ValueError("Different crossed drawing or fixture")
    for name, mesh in meshes.items():
        row = drawings[name]
        record = results["results"][name]
        if row["mass_mDa"] != record["mass_mDa"]:
            raise ValueError("Unexpected crossed mass")
        yield (
            name,
            mesh,
            dict(
                study="crossed-gears",
                key=row["interior"],
                teeth=row["word"],
                mass_mDa=row["mass_mDa"],
                static=[table(record)],
            ),
        )
    parents, _ = new_wheels.frozen(SOURCES["reports/new-wheels.json"])
    driver, body = new_wheels.cp.c.stock()
    for family in new_wheels.a.FAMILIES:
        p = next(q for q in parents if q["family"] == family)
        rotor = body.build(p["body_carbons"]).part
        mesh = gears.f.parts.Mesh(driver, rotor)
        yield (
            p["id"],
            mesh,
            dict(
                study="bounded-chains",
                key=p["carbon_sha256"],
                teeth="963",
                mass_mDa=p["pair_mDa"],
                static=[],
                seed=p["seed"],
            ),
        )


def build():
    settings = read("configs/service-motion.json")["settings"]
    args = (0, settings["register"], settings["span_A"], settings["axial_A"])
    if args != (0, 5, 81.5, -5.75):
        raise ValueError("Unexpected installation")
    sites = {}
    records = {}
    driver = None
    for name, mesh, record in inventory():
        if not re.fullmatch(r"[a-z0-9.-]+", name) or name in records:
            raise ValueError("Repeated or invalid name")
        first, second = mesh.place(mesh.poses(*args))
        fixed = part(sites, first.xyz, first.numbers, mesh.driver.bonds)
        moving = part(sites, second.xyz, second.numbers, mesh.follower.bonds)
        if (
            driver is not None
            and fixed != driver
            or (mesh.driver.teeth, mesh.follower.teeth) != (8, 16)
            or fixed["mass_mDa"] + moving["mass_mDa"] != record["mass_mDa"]
        ):
            raise ValueError("Different driver or mass")
        driver = fixed
        records[name] = dict(**record, follower=moving)
    if len(records) != 21 or len({r["follower"]["indices"] for r in records.values()}) != len(
        records
    ):
        raise ValueError("Unexpected inventory")
    # The coordinates already include the common viewing pose. No display transform is saved.
    return dict(
        version=1,
        sources=SOURCES,
        cad=CAD,
        notice=NOTICE.read_text(encoding="utf-8"),
        pose=dict(turn=0, register=args[1], span_A=args[2], axial_A=args[3]),
        reference="S8-H16",
        driver=driver,
        designs=records,
        z=pack([k[0] for k in sites], "u1"),
        xyz=base64.b64encode(b"".join(k[1] for k in sites)).decode("ascii"),
    )


def render(data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(payload) > 5_000_000 or "<" in payload:
        raise ValueError("Unexpected size or markup in gallery data")
    return (PREFIX + payload + ";\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = build()
    raw = render(data)
    if args.check:
        if args.output.is_symlink() or args.output.read_bytes() != raw:
            parser.error("Gallery differs from the frozen studies")
    else:
        with args.output.open("xb") as stream:
            stream.write(raw)
    print(len(data["designs"]), "designs", len(raw), "bytes", digest(args.output))
    print([k for k in data["designs"] if "." in k])


if __name__ == "__main__":
    main()
