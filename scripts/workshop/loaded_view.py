"""Show two lighter variants of one actual structure through both load cycles."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np

from atompile import resources
from atompile.fetch import digest

if __package__:
    from . import check_compliance as audit
else:
    import check_compliance as audit

c = audit.c
FILE = Path("examples/assembly/flex.html")
SOURCE = (
    (
        audit.MEASUREMENT,
        "2eb72ec81d4d9db54ed1f4368c2e11d45c62b25ac667d3b1bc9baab4a24d2786",
        Path("reports/compliance-audit.json"),
        "445560ce2f6edd846e5d53f08c7611e18b5f4a16622f7e7dfad36b281dc1f351",
    ),
    (
        audit.LIGHTER,
        "78d930c58a0e07c9015568e1d57ec429c6562f6eb0da97ded643408f1de8c1d9",
        Path("reports/lighter-response-audit.json"),
        "756ac2af67242c9ff41ce1c6adca19506758a55259cf9bd7d2b2a8263fcf59a1",
    ),
)
FAMILY = ("updated-240317", "240317-refresh-296", "240317-refresh-434")
BASE = 500
AMP = 500000
RELEASE = 100000000


def binary(values, scale=1, kind="<i2"):
    x = np.rint(np.asarray(values, dtype=float) * scale)
    size = np.iinfo(kind)
    if not np.isfinite(x).all() or x.min() < size.min or x.max() > size.max:
        raise ValueError("Outside the storage range")
    return base64.b64encode(x.astype(kind).tobytes()).decode("ascii")


def decode(blob, n, width, scale=1, kind="<i2"):
    x = np.frombuffer(base64.b64decode(blob, validate=True), dtype=kind).reshape(n, width)
    return x.astype(float) / scale


def readings(group, folder=None):
    p, pin, proof, hashcode = SOURCE[group]
    if digest(p) != pin or digest(proof) != hashcode:
        raise ValueError("Changed load data")
    data = json.loads(p.read_bytes())
    checked = json.loads(proof.read_bytes())
    if checked["observations"] != pin:
        raise ValueError("Changed verification")
    jobs = audit.inventory(data, folder, bool(group))[1] if folder is not None else {}
    return data, {(q["body"], q["index"]): q for q in checked["points"]}, jobs


def drawing(name, driver, record, jobs, checks, cfg):
    part, folder, parent = jobs[name]
    if parent != FAMILY[0]:
        raise ValueError("Expected one family")
    z, x = part.atoms.numbers, part.atoms.xyz
    n = len(z)
    item = dict(atomic_numbers=z, positions_angstrom=x)
    rows = record["readings"][name]
    grade = c.score.assess(cfg, rows)
    if record["judgments"][name] != grade or grade["status"] == "unresolved":
        raise ValueError("Expected resolved measurements")
    frames = []
    first = previous = None
    for row in rows:
        i = row["index"]
        file = c.state_file(folder, parent, i)
        if file.is_symlink() or file.stat().st_size != 48 * n:
            raise ValueError("Unexpected state file")
        state = audit.state.array(n, file.read_bytes(), row["state_sha256"])
        actual = audit.state.compare(item, row, state, first, previous)
        if any(checks[name, i][k] != v for k, v in actual.items()):
            raise ValueError("Unverified state")
        y = state[:, :3]
        load = row["load_pN_nm"]
        scale = BASE if i == 0 else AMP if load else RELEASE
        xyz = y if i == 0 else y - first
        blob = binary(xyz, scale)
        restored = decode(blob, n, 3, scale)
        if not np.allclose(restored, xyz, rtol=0, atol=0.500001 / scale):
            raise ValueError("Inaccurate coordinates")
        frames.append(
            dict(
                load=load,
                angle=row["angle_mdeg"] - rows[0]["angle_mdeg"],
                shift=row["max_departure_A"],
                scale=scale,
                xyz=blob,
                sha256=row["state_sha256"],
            )
        )
        if first is None:
            first = y
        previous = y
    return dict(
        name=name,
        n=n,
        mass=c.f.c.mass(driver.atoms) + c.f.c.mass(part.atoms),
        species=binary(z, kind="u1"),
        hydrogens=int((z == 1).sum()),
        status=grade["status"],
        grade=grade,
        frames=frames,
    )


def payload(earlier, later):
    cfg, plan = c.inputs()
    prior = readings(0, earlier)
    extra = readings(1, later)
    driver = c.f.c.stock()[0]
    shapes = []
    for i, name in enumerate(FAMILY):
        record, checks, jobs = extra if i else prior
        q = drawing(name, driver, record, jobs, checks, cfg)
        expected = record["drawings"][name]["pair_mDa"] if i else plan["drawings"][name]["mass_mDa"]
        if q["mass"] != expected:
            raise ValueError("Unexpected pair mass")
        shapes.append(q)
    return dict(
        version="compliance-views-v1",
        band=cfg["band_mdeg"],
        recovery=cfg["return_mdeg"],
        travel=cfg["return_site_A"],
        reference=plan["drawings"]["reference"]["mass_mDa"],
        shapes=shapes,
    )


def build(data):
    source = Path(__file__).with_suffix(".html").read_text()
    raw = json.dumps(data, allow_nan=False, separators=(",", ":"))
    if "<" in raw or source.count("{{DATA}}") != 1 or source.count("{{NOTICE}}") != 1:
        raise ValueError("Unexpected template")
    return source.replace("{{DATA}}", raw).replace(
        "{{NOTICE}}", html.escape(resources.MOORE_NOTICE.read_text())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--lighter", type=Path, required=True)
    p.add_argument("--out", type=Path, default=FILE)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    page = build(payload(args.original, args.lighter))
    if args.verify:
        if page != args.out.read_text():
            raise ValueError("Different page")
    else:
        with args.out.open("x") as output:
            output.write(page)
    print(args.out, digest(args.out))


if __name__ == "__main__":
    main()
