"""Measure elemental coverage in AtomPile and in the geometries used for fitting."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from atompile.fetch import atomic_json, digest
from atompile.index import batch_keys
from atompile.records import SYMBOLS, lens
from atompile.snapshot import Snapshot
from atompile.stream import frame_batches

SPLITS = ("train", "validation", "test", "audit")
CATEGORIES = (
    "C",
    "C_and_H",
    "other_within_H_B_C_N_Si_Ge",
    "carbon_with_other_elements",
    "other_without_carbon",
)
WIDTH = len(SYMBOLS)


def histogram(batch):
    """One small integer histogram per frame, including repeated sites."""
    numbers = pc.list_flatten(batch["atomic_numbers"])
    n = batch["n_atoms"].to_numpy()
    if (
        len(batch) == 0
        or not np.all(n > 0)
        or not np.array_equal(n, lens(batch["atomic_numbers"]))
        or numbers.null_count
    ):
        raise ValueError("Malformed atomic numbers")
    z = numbers.to_numpy()
    if z.min() < 1 or z.max() >= WIDTH:
        raise ValueError("Invalid physical element")
    counts = np.bincount(np.repeat(np.arange(len(n)) * WIDTH, n) + z, minlength=WIDTH * len(n))
    return counts.reshape(len(n), WIDTH)


def classes(h, n):
    carbon = h[:, 6]
    pure = carbon == n
    ch = (carbon > 0) & (carbon + h[:, 1] == n)
    six = h[:, [1, 5, 6, 7, 14, 32]].sum(axis=1) == n
    return np.select([pure, ch, six, carbon > 0], [0, 1, 2, 3], default=4)


def list_counts(arr):
    return {SYMBOLS[int(j)]: int(arr[j]) for j in np.flatnonzero(arr)}


class Scope:
    def __init__(self):
        self.sites = np.zeros(WIDTH, dtype=np.int64)
        self.frames = self.sites.copy()
        self.distinct = self.sites.copy()
        self.forces = self.sites.copy()
        self.channels = np.zeros((len(CATEGORIES), 4), dtype=np.int64)
        self.axes = np.zeros(4, dtype=np.int64)
        self.lengths = Counter()
        self.sources = [set() for _ in SYMBOLS]

    def update(self, b):
        h = histogram(b)
        n = b["n_atoms"].to_numpy()
        kinds = classes(h, n)
        pbc = pc.list_flatten(b["pbc"])
        if not np.all(lens(b["pbc"]) == 3) or pbc.null_count:
            raise ValueError("Expected three periodic flags per structure")
        axes = pbc.to_numpy(zero_copy_only=False).reshape(-1, 3).sum(axis=1, dtype=np.int64)
        self.axes += np.bincount(axes, minlength=4)
        first = b["first"].to_numpy(zero_copy_only=False)
        force = pc.is_valid(b["force_origin"]).to_numpy(zero_copy_only=False)
        if not np.array_equal(lens(b["forces_ev_a"]), n * force):
            raise ValueError("Force counts disagree")
        observed = h > 0
        self.sites += h.sum(axis=0)
        self.frames += observed.sum(axis=0)
        self.distinct += np.sum(observed, where=first[:, None], axis=0, dtype=np.int64)
        self.forces += np.sum(h, where=force[:, None], axis=0)
        for j, w in enumerate((None, n, force, n * force)):
            self.channels[:, j] += np.bincount(kinds, weights=w, minlength=len(CATEGORIES)).astype(
                np.int64
            )
        values, counts = np.unique(n, return_counts=True)
        self.lengths.update(dict(zip(values.tolist(), counts.tolist(), strict=True)))
        source = b["source"][0].as_py()
        if not pc.all(pc.equal(b["source"], source)).as_py():
            raise ValueError("Mixed sources")
        for i in np.flatnonzero(np.any(observed, axis=0)):
            self.sources[i].add(source)

    def summary(self):
        c = sorted(self.lengths)
        cum = np.cumsum([self.lengths[n] for n in c])
        names = ("frames", "sites", "force_frames", "force_sites")
        return dict(
            totals=dict(zip(names, self.channels.sum(axis=0).tolist(), strict=True)),
            by_composition={
                name: dict(zip(names, line.tolist(), strict=True))
                for name, line in zip(CATEGORIES, self.channels, strict=True)
            },
            periodic_axes=self.axes.tolist(),
            sizes={
                str(p): c[int(np.searchsorted(cum, p * cum[-1] / 100))]
                for p in (0, 50, 90, 95, 99, 100)
            },
            elements=int(np.count_nonzero(self.sites)),
            sites=list_counts(self.sites),
            frames=list_counts(self.frames),
            distinct=list_counts(self.distinct),
            force_sites=list_counts(self.forces),
        )


def fitting(snapshot):
    """Count each underlying ordered geometry once across placement, force SFT and force play."""
    seen = set()
    counts = np.zeros(WIDTH, dtype=np.int64)
    occurrences = counts.copy()
    for config, role, field in (
        ("science_examples", "train", "frames"),
        ("force_frames", "train", "frame"),
        ("force_frames", "play", "frame"),
    ):
        for rows in snapshot.batches(config, role, columns=[field], batch_size=512):
            data = rows[field] if field == "frame" else pc.list_flatten(rows[field])
            b = pa.RecordBatch.from_struct_array(data)
            hashes, _, splits, _ = batch_keys(b)
            if set(splits) != {"train"}:
                raise ValueError("Non-training geometry in fitting")
            h = histogram(b)
            for key, v in zip(hashes, h, strict=True):
                identifier = key.tobytes()
                if identifier not in seen:
                    seen.add(identifier)
                    counts += v
                    occurrences += v > 0
    return dict(
        geometries=len(seen),
        sites=int(counts.sum()),
        counts=list_counts(counts),
        frames=list_counts(occurrences),
    )


def scan(snapshot):
    scopes = {}
    combined = Scope()
    for role in SPLITS:
        x = Scope()
        milestone = 2_000_000
        for b in frame_batches(snapshot.root, split=role, sha256=snapshot.sha256, batch_size=4096):
            x.update(b)
            if x.lengths.total() >= milestone:
                print(role, x.lengths.total(), flush=True)
                milestone += 2_000_000
        scopes[role] = x.summary()
        for key in ("sites", "frames", "distinct", "forces", "channels", "axes"):
            getattr(combined, key)[:] += getattr(x, key)
        combined.lengths.update(x.lengths)
        for i, seen in enumerate(x.sources):
            combined.sources[i].update(seen)
        print(role, scopes[role]["totals"], flush=True)
    return scopes, combined


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    snapshot = Snapshot(args.snapshot, sha256=args.sha256)
    if args.out.resolve().is_relative_to(snapshot.root):
        p.error("Keep reports outside the dataset")
    pa.set_cpu_count(1)
    fit = fitting(snapshot)
    print(fit["geometries"], "fitting geometries", fit["sites"], "sites", flush=True)
    scopes, all_data = scan(snapshot)
    overall = all_data.summary()
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out / "elements.csv"
    with table.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "Z",
                "element",
                "sources",
                "frames",
                "geometries",
                "sites",
                "sites_with_forces",
                "fit_geometries",
                "sites_in_fit_geometries",
                *(s + "_frames" for s in SPLITS),
            ]
        )
        for i, name in enumerate(SYMBOLS):
            if name not in overall["sites"]:
                continue
            w.writerow(
                [
                    i,
                    name,
                    len(all_data.sources[i]),
                    overall["frames"][name],
                    overall["distinct"][name],
                    overall["sites"][name],
                    overall["force_sites"].get(name, 0),
                    fit["frames"].get(name, 0),
                    fit["counts"].get(name, 0),
                    *(scopes[s]["frames"].get(name, 0) for s in SPLITS),
                ]
            )
    atomic_json(
        args.out / "elements.json",
        dict(snapshot=snapshot.sha256, csv=digest(table), all=overall, fit=fit, splits=scopes),
    )
    print(overall["totals"], overall["elements"], flush=True)


if __name__ == "__main__":
    main()
