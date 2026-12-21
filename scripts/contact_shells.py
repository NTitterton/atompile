"""Compare the full neighbor geometry shown to the force model at the matched training sites."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path

import contact_context as ctx
import contact_training as training
import numpy as np

from atompile import tasks
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm import local_axes

COVERAGE = Path("reports/wider-contacts.json")
SUPPLEMENT = Path("reports/contact-training.json")
TRIANGLE = np.triu_indices(9, 1)


def matrix(delta):
    """Integer microangstroms, with the central H pinned at row 0."""
    v = np.vstack([np.zeros(3), delta])
    if v.shape != (9, 3) or not np.isfinite(v).all():
        raise ValueError("Need eight neighbors")
    return np.floor(np.linalg.norm(v[:, None] - v, axis=2) * 1e6 + 0.5).astype(np.int32)


@lru_cache(maxsize=8)
def mappings(ns):
    """Every element-preserving assignment with a fixed center, in element-sorted order."""
    if len(ns) != 8 or tuple(sorted(ns)) != ns or not set(ns) <= {1, 6}:
        raise ValueError("Expected eight sorted hydrogen or carbon neighbors")
    choices = [list(permutations(i + 1 for i, z in enumerate(ns) if z == a)) for a in (1, 6)]
    return np.asarray([(0, *h, *c) for h, c in product(*choices)], np.int16)


def compare(ref_z, ref_d, z, d):
    if sorted(z) != sorted(ref_z) or len(z) != 8:
        return None
    ref_idx = np.argsort(ref_z, kind="stable")
    idx = np.argsort(z, kind="stable")
    ma = matrix(ref_d[ref_idx])
    mb = matrix(d[idx])
    # Mapping order is irrelevant to the first test. One-dimensional matching
    # under maximum error is minimized by pairing the ordered radii per element.
    radial = max(
        int(
            np.max(
                np.abs(np.sort(ma[0, 1:][ref_z[ref_idx] == a]) - np.sort(mb[0, 1:][z[idx] == a]))
            )
        )
        for a in set(z)
    )
    options = mappings(tuple(map(int, z[idx])))
    aa, bb = TRIANGLE
    errors = np.abs(mb[options[:, aa], options[:, bb]] - ma[aa, bb]).max(axis=1)
    winner = int(errors.argmin())
    order = np.empty(8, int)
    order[ref_idx] = idx[options[winner, 1:] - 1]
    nearest = int(errors[winner])
    ref = matrix(ref_d)
    fit = matrix(d[order])
    if (z[order] != ref_z).any() or int(np.abs(ref - fit).max()) != nearest or radial > nearest:
        raise ValueError("Invalid assignment")
    return dict(radial=radial, maximum=nearest, order=order.tolist())


def references(d):
    cfg = d["settings"]
    if ctx.wide.cov.targets(cfg) != d["references"]:
        raise ValueError("Unexpected reference geometry")
    out = {}
    for k, r in d["references"].items():
        path = ctx.wide.cov.TARGETS / (k + ".xyz")
        z = np.loadtxt(path, skiprows=2, dtype=str, usecols=0)
        p = np.loadtxt(path, skiprows=2, usecols=(1, 2, 3))
        h = r["center"]
        axes = local_axes.isolated(p, h)
        if axes is None or len(axes.order) != 8 or max(axes.order) >= 32 or z[h] != "H":
            raise ValueError("Unsupported reference shell")
        ids = axes.order
        if not set(z[ids]) <= {"C", "H"}:
            raise ValueError("Unsupported reference atoms")
        out[k] = (np.where(z[ids] == "C", 6, 1), p[ids] - p[h], ids)
    return out


def train_sites(carbon, mixed, d, report):
    pin = ctx.load(SUPPLEMENT)["sha256"]
    s = Snapshot(carbon, sha256=pin)
    frames = {r["carbon_row"]: r for b in s.batches("frames", "train") for r in b.to_pylist()}
    _, rows = training.selected()
    for r in rows:
        yield "carbon", r, frames[r["row"]]
    rows, data, x = ctx.read(mixed, "train", d, report["plan"])
    if (
        x["locator"] != report["splits"]["train"]["matched_sites"]
        or x["additional"] != report["splits"]["train"]["observations"]
    ):
        raise ValueError("Unexpected input digest")
    i = 0
    frame_number = 0
    for b in data.iter_batches(batch_size=256, use_threads=False):
        for frame in b.to_pylist():
            if rows[i]["ordinal"] != frame_number:
                raise ValueError("Lost mixed-site frame")
            while i < len(rows) and rows[i]["ordinal"] == frame_number:
                r = rows[i]
                if any(r[k] != frame[k] for k in ("frame_row", "lock_id")):
                    raise ValueError("Unknown source address")
                yield "mixed", r, frame
                i += 1
            frame_number += 1
    if i != len(rows):
        raise ValueError("Missing mixed sites")


def scan(items, refs, limit):
    summary = {
        kind: {name: dict(counts=Counter(), best=None) for name in refs}
        for kind in ("carbon", "mixed", "combined")
    }
    seen = set()
    for kind, r, f in items:
        h = r["hydrogen"]
        row = r["row" if kind == "carbon" else "ordinal"]
        token = (kind, row, h)
        if (
            token in seen
            or r["split"] != "train"
            or f["composition_split"] != "train"
            or f["in_audit"]
            or f["atomic_numbers"][h] != 1
            or any(r[k] != f[k] for k in ("source", "geometry_sha256"))
        ):
            raise ValueError("Site identity or split changed")
        seen.add(token)
        env = tasks.neighbors(f, h, limit=240000)
        axes = local_axes.local(env[1]) if env is not None else None
        eligible = [name for name in refs if r[name] <= limit]
        if not eligible:
            raise ValueError("Missing reference")
        for name in eligible:
            target, delta, original = refs[name]
            status = Counter(triangle=1)
            record = None
            if axes is not None and len(axes.order) == 8:
                status["complete"] = 1
                ids = env[0][axes.order]
                z = np.asarray(f["atomic_numbers"])[ids]
                offsets = env[1][axes.order]
                match = compare(target, delta, z, offsets)
                if match is not None:
                    status["composition"] = 1
                    status["radial"] += int(match["radial"] <= limit)
                    status["all_distances"] += int(match["maximum"] <= limit)
                    order = match["order"]
                    edges = matrix(offsets[order])[TRIANGLE].tolist()
                    record = dict(
                        kind=kind,
                        row=row,
                        source=r["source"],
                        hydrogen=h,
                        geometry_sha256=r["geometry_sha256"],
                        triangle_error=r[name],
                        **match,
                        neighbors=ids[order].tolist(),
                        distances=edges,
                    )
            for key in (kind, "combined"):
                group = summary[key][name]
                group["counts"].update(status)
                winner = group["best"]
                if record and (winner is None or record["maximum"] < winner["maximum"]):
                    group["best"] = record
    for src in summary.values():
        for stats in src.values():
            c = stats["counts"]
            stats["counts"] = {
                k: c[k] for k in ("triangle", "complete", "composition", "radial", "all_distances")
            }
    return dict(train_sites=len(seen), groups=summary)


def validate_counts(mixed, d, report):
    """Require matching site digests and addresses across machines and batch sizes."""
    for split, v in report["splits"].items():
        _, _, x = ctx.read(mixed, split, d, report["plan"])
        if (
            x["totals"] != v["counts"]
            or x["locator"] != v["matched_sites"]
            or x["additional"] != v["observations"]
        ):
            raise ValueError("Different mixed-site scan")


def run(carbon, mixed):
    d = ctx.load(ctx.sites.CENSUS)
    report = ctx.load(COVERAGE)
    if report["plan"]["carbon"] != digest(ctx.sites.CENSUS) or report["plan"]["source"] != digest(
        Path(ctx.wide.__file__)
    ):
        raise ValueError("Different triangle scan")
    validate_counts(mixed, d, report)
    refs = references(d)
    limit = round(d["settings"]["primary_angstrom"] * 1e6)
    result = scan(train_sites(carbon, mixed, d, report), refs, limit)
    result.update(
        reference={
            k: dict(
                numbers=z.tolist(), indices=idx.tolist(), distances=matrix(x)[TRIANGLE].tolist()
            )
            for k, (z, x, idx) in refs.items()
        },
        tolerance_microangstrom=limit,
        triangle_reports=[digest(ctx.sites.CENSUS), digest(COVERAGE)],
        supplement=ctx.load(SUPPLEMENT)["sha256"],
        reader=digest(Path(__file__)),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("carbon_training", type=Path)
    p.add_argument("mixed", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(x.resolve()) for x in [a.carbon_training, a.mixed]):
        p.error("Keep reports outside the data")
    result = run(a.carbon_training, a.mixed)
    atomic_json(a.out, result)
    for k, rec in result["groups"]["combined"].items():
        print(k, rec["counts"], (rec["best"] or {}).get("maximum"))
