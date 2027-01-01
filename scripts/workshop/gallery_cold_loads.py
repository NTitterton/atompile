"""Build a small offline atlas of the four measured cold-start wheels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from atompile import cold_loads as g
from atompile.fetch import digest

loads = g.loads
PINS = {
    "reports/gallery-two-cuts.json": "49fb38c83ce6333d391bc35cfce9aad16b5f5d8c506d824c8d664988ab9232ec",
    "site/blanks.js": "9d8eb24039c33be4b5bb5040a4310e50fa42810d753444b1e78a8032bd2161d3",
    "site/carve.js": "bffd11d8601c4fcc97ecb5cb35ccf039243ffc69f76d94b9478f8794291bb28e",
    "site/renderer.js": "71a5d5d2a455e49aef30cab9699eb93d3c51d5949a20d1913710259553e88450",
    "reports/gallery-two-cuts-check.json": "1d27d7766614e868fc5c058985eff16d994e9582159bb2245971928964d7f9bc",
    "src/atompile/cold_loads.py": "736d06b5ae2f6e68e4bf25cf3e216de3bda45f39d89dd49f05d5a407021bd2aa",
    "src/atompile/cut_loads.py": "50e9a7acfc12e2c9c1bc0ea738cd9f6cdd34b59ef4bf955da47c390070c4985c",
    "src/nanollm/workshop/cold_loads.py": "3bb4ba97be4cb9d44d324e8ddc3b65c4f82de09ea6fba1ceb97fb041e8368550",
    "configs/cold-loads.json": "bb075f29e79d341fca742e7d939d7adc408eff80895b3e97243b34f3dfc27206",
}
WHEELS = (g.COLD, g.PRIOR, g.EQUAL, g.UNIFORM)
NOMINAL = (120, 119, 118, 111)
PLAN = Path("configs/cold-loads.json")
DATA = Path("site/braking.js")
OUT = Path("reports/gallery-cold-loads.json")
PREFIX = b"window.nanoBrakes = "
LIMIT = 950000
METRICS = ("mean_torque_pN_nm", "work_eV", "supply_eV", "uniform_eV", "power_nW")
COLUMNS = ("ok", "status", "rejected", *METRICS)


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def require(files):
    for filename, expected in files.items():
        path = Path(filename)
        if path.is_symlink() or not path.is_file() or digest(path) != expected:
            raise ValueError("Unexpected input " + filename)


def record(observation):
    """A completed trajectory may still fail mechanics or run over budget."""
    r = observation
    done = r["status"] == "completed"
    reasons = list(r["rejected"])
    if r["blocked"]:
        reasons.append("supply")
    metrics = [r.get(k) for k in METRICS]
    if (
        type(r["ok"]) is not bool
        or type(r["blocked"]) is not bool
        or not re.fullmatch("[a-z_]+", r["status"])
        or not all(re.fullmatch("[a-z_]+", q) for q in reasons)
        or any(
            type(x) not in (int, float) or not math.isfinite(x) for x in metrics if x is not None
        )
        or (done and None in metrics)
        or (not done and any(v is not None for v in metrics))
        or (done and r["passed"] and r["blocked"] != (r["supply_eV"] > 80))
        or r["ok"] != (done and not reasons)
        or r["ok"]
        and (min(metrics) <= 0 or r["uniform_eV"] > r["work_eV"] + 1e-10)
    ):
        raise ValueError("Invalid start measurement or unexplained rejection")
    return [r["ok"], r["status"], reasons, *metrics]


def coverage(table):
    """Reconstruct per-load and joint starts from what the browser receives."""
    masks = [set() for _ in loads.LOADS]
    if len(table) != 128:
        raise ValueError("Expected every opening and motor program")
    for i, row in enumerate(table):
        for k, pair in zip(loads.STEPS, row, strict=True):
            if len(pair) != 2 or any(len(obs) != len(COLUMNS) for obs in pair):
                raise ValueError("Need exactly two full measurements")
            if all(obs[0] for obs in pair):
                masks[k].add(i)
    return [len(m) for m in masks], sorted(set.intersection(*masks))


def section(name, band, drawing, score):
    if drawing["name"] != name or drawing["mass_mDa"] != loads.MASS:
        raise ValueError("Wrong gear")
    table = [
        [[record(brake[step][key]) for step in loads.PANELS] for brake in band]
        for key in loads.CODE
    ]
    counts, all_ids = coverage(table)
    if (
        counts != score["counts"]
        or [list(loads.CODE[i]) for i in all_ids] != score["throughout"]
        or len(all_ids) != score["robust"]
    ):
        raise ValueError("Published score and exported observations differ")
    return dict(
        pattern=name,
        driver=drawing["driver"],
        follower=drawing["follower"],
        counts=counts,
        throughout=all_ids,
        starts=table,
    )


def figures(entries, sources):
    if (
        len(entries) != 4
        or len({e["pattern"] for e in entries}) != 4
        or len({e["follower"] for e in entries}) != 4
        or len({e["driver"] for e in entries}) != 1
        or loads.PANELS != ("5fs", "1.25fs")
    ):
        raise ValueError("Need four distinct followers and a common driver")
    data = dict(
        version=1,
        sources=sources,
        wheels=entries,
        pair_mDa=loads.MASS,
        starts=loads.CODE,
        steps_fs=[5, 1.25],
        loads_pN_nm=loads.LOADS,
        columns=COLUMNS,
    )
    raw = PREFIX + encode(data) + b";\n"
    if len(raw) > LIMIT or b"<" in raw:
        raise ValueError("Unexpected script size or syntax")
    return raw


def recover(blanks, entries):
    """Match the exact Two Cuts inventory to the measured assemblies."""
    import numpy as np

    from nanollm.workshop import inspection_archive as stock

    lab = stock.stock()[0]
    # Rebuild with only the source atoms and the cap table shipped in the gallery.
    script = Path("scripts/workshop/gallery_two_cuts.py")
    ticket = json.loads(Path("reports/gallery-two-cuts.json").read_bytes())
    if script.is_symlink() or ticket["program"] != digest(script):
        raise ValueError("Unrecognized coordinate builder")
    if __package__:
        from . import gallery_two_cuts as mod
    else:
        import gallery_two_cuts as mod
    if not blanks.startswith(mod.PREFIX) or not blanks.endswith(b";\n"):
        raise ValueError("Expected gallery coordinate table")
    data = json.loads(blanks[len(mod.PREFIX) : -2])
    driver, body = map(mod.unpack, (data["driver"], data["stock"]))
    lookup = {(a, b): xyz for a, b, *xyz in data["caps"]}
    if data["positions"] != [mod.orientation(i) for i in range(16)]:
        raise ValueError("Changed opening conventions")
    for entry in entries:
        name = entry["pattern"]
        part = mod.recover(body, np.array(data["ring"]), np.array(data["core"]), lookup, name)
        if (
            entry["follower"] != part.signature()
            or lab.follower(name).signature() != part.signature()
            or driver.signature() != entry["driver"]
            or entry["driver"] != lab.driver.signature()
            or len(driver.numbers) + len(part.numbers) != 13880
            or driver.mass_mDa + part.mass_mDa != loads.MASS
        ):
            raise ValueError("Gallery and study geometries differ")
    return len(entries)


def build(sha256):
    from nanollm.workshop import cold_loads as h

    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("Expected the Cold Loads report digest")
    require(PINS | {str(g.OUT): sha256})
    study = json.loads(g.OUT.read_bytes())
    plan = json.loads(PLAN.read_bytes())
    sources = PINS | plan["sources"] | {str(g.OUT): sha256, str(g.RAW): study["archive"]}
    require(sources)
    earlier = json.loads(h.base.OUT.read_bytes())
    pin = plan["sources"][str(h.NOMINAL)]
    stamp, saved = h.prepare(pin, False)
    raw = h.m.common.read(h.RAW, h.LIMIT)
    for row in saved + raw:
        h.base.group(row["key"], row["records"])
    panels = g.join(stamp["drawings"], h.cfg.settings(), saved, raw)
    controls = h.controls()
    grades = g.grade(controls, panels)
    steps = sum(o["result"]["steps"] for block in raw for o in block["records"])
    expected = dict(
        **stamp,
        **grades,
        recorded=2048,
        repeated=2048,
        reused=512,
        steps=steps,
        payload=hashlib.sha256(h.encode(raw)).hexdigest(),
        archive=digest(g.RAW),
    )
    if encode(expected) != encode(study) or len(saved) != 64 or len(raw) != 256:
        raise ValueError("Cold Loads report did not reproduce")
    drawings = earlier["drawings"] | stamp["drawings"]
    bands = controls | panels
    entries = [section(w, bands[w], drawings[w], study["scores"][w]) for w in WHEELS]
    if tuple(row["counts"][loads.MID] for row in entries) != NOMINAL:
        raise ValueError("Changed mid-load scores")
    pair_count = recover(Path("site/blanks.js").read_bytes(), entries)
    body = figures(entries, sources)
    ticket = dict(
        version=1,
        program=digest(Path(__file__)),
        sources=sources,
        sha256=hashlib.sha256(body).hexdigest(),
        bytes=len(body),
        atoms=13880,
        pairs=pair_count,
        measurements=pair_count * 128 * 5 * 2,
        nominal=list(NOMINAL),
        complete=[len(v["throughout"]) for v in entries],
    )
    return body, encode(ticket) + b"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="SHA-256 of reports/cold-loads.json")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(f.is_symlink() or f.exists() != args.verify for f in (OUT, DATA)):
        p.error("Use new output files or verify the existing pair")
    body, ticket = build(args.source)
    for path, raw in ((DATA, body), (OUT, ticket)):
        if args.verify:
            if path.read_bytes() != raw:
                raise ValueError("Different recovered data")
        else:
            with path.open("xb") as f:
                f.write(raw)
        print(path, digest(path), len(raw))


if __name__ == "__main__":
    main()
