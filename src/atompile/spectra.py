"""Cross-check the units of the two PubChemQC frontier orbital collections."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .catalog import Catalog
from .fetch import check_receipt, digest
from .pubchemqc import objects, orbitals
from .tasks import split_for

# cclib's historical conversion constant, not the latest CODATA recommendation.
EV_PER_HARTREE = 27.21138505
RESOLUTION = EV_PER_HARTREE * 1e-5
ORBITAL = ["homo_native", "lumo_native", "gap_native"]
REFERENCES = {
    "worked_example": "https://arxiv.org/pdf/2305.18454#page=47",
    "pm6": "https://arxiv.org/abs/1904.06046",
    "output_units": "https://cclib.github.io/data.html",
    "parser": "https://github.com/cclib/cclib/blob/v1.7.2/cclib/parser/gaussianparser.py#L1114-L1159",
    "factor": "https://github.com/cclib/cclib/blob/master/cclib/parser/utils.py",
}


def example(shard, raw):
    path = shard.local(raw)
    stamp = check_receipt(shard, path)
    if shard.checksum != "sha256:" + stamp.sha256:
        raise ValueError("Expected a complete PubChemQC object")
    with path.open() as stream:
        for index, item in enumerate(objects(stream)):
            if item["cid"] > 962:
                break
            if item["cid"] != 962:
                continue
            plotted = orbitals(item)
            if (
                item["atomic-numbers"] != [8, 1, 1]
                or item["state"] != "S0"
                or not plotted
                or item["charge"] != 0
                or item["multiplicity"] != 1
            ):
                raise ValueError("Different CID 962 observation")
            if shard.source.id == "pcq-b3lyp":
                for name, value in zip(
                    ORBITAL, (-7.926676465065, 1.8639798759250006, 9.790656340990001), strict=True
                ):
                    if abs(plotted[name][0] - value) > 1e-10:
                        raise ValueError("Mismatch with the published example")
                if (
                    abs(item["total-energy"] + 2079.166848697776) > 1e-9
                    or abs(item["dipole-moment"] - 2.0276952463259854) > 1e-9
                ):
                    raise ValueError("Wrong energy or dipole of water")
            return dict(
                cid=962,
                row=index,
                object=shard.path,
                sha256=stamp.sha256,
                xyz=np.array(item["coordinates"]).reshape(3, 3).tolist(),
                **plotted,
            )
    raise ValueError("Worked example absent")


def values(table):
    counts = [pc.list_value_length(table[k]).fill_null(0).to_numpy() for k in ORBITAL]
    if not np.isin(counts[0], [0, 1, 2]).all() or any(
        not np.array_equal(counts[0], v) for v in counts[1:]
    ):
        raise ValueError("Broken orbital channels")
    h, lumo, g = [pc.list_flatten(table[k]).to_numpy() for k in ORBITAL]
    if any(not np.isfinite(s).all() for s in (h, lumo, g)) or not np.allclose(
        g, lumo - h, atol=1e-9, rtol=0
    ):
        raise ValueError("Inconsistent orbital energies")
    channels = np.bincount(counts[0], minlength=3)
    return np.stack((h, lumo, g), axis=1), Counter(
        rows=len(table),
        missing=int(channels[0]),
        one_channel=int(channels[1]),
        two_channels=int(channels[2]),
    )


def quantization(samples):
    if not len(samples) or samples.shape[1] != 3:
        raise ValueError("Missing spectra")
    delta = np.abs(samples - np.rint(samples / RESOLUTION) * RESOLUTION)
    return dict(
        values=samples.size,
        outside_grid=int((delta > 1e-8).sum()),
        max_residual_ev=float(delta.max()),
        nonpositive_gaps=int((samples[:, 2] <= 0).sum()),
        percentile_05_50_95={
            key: np.quantile(x, (0.05, 0.5, 0.95)).tolist()
            for key, x in zip(ORBITAL, samples.T, strict=True)
        },
    )


def verify(data, raw, work, *, allow_partial=False):
    catalog = Catalog.load()
    results = {}
    objects_used = {}
    water = {}
    for source in ("pcq-b3lyp", "pcq-pm6"):
        arrays = []
        counts = Counter()
        locked = list(catalog.select([source]))
        water[source] = example(locked[0], raw)
        for shard in locked:
            key = shard.token[:16]
            stamp = work / source / (key + ".json")
            if not stamp.exists() and allow_partial:
                continue
            info = json.loads(stamp.read_bytes())
            path = data / "orbitals" / source / (key + ".parquet")
            if (
                not info["full_object"]
                or info["token"] != shard.token
                or shard.checksum != "sha256:" + info["input_sha256"]
                or info["signal"]["sha256"] != digest(path)
            ):
                raise ValueError("Unverified orbital data")
            objects_used[source + "-" + path.name] = info["signal"]["sha256"]
            block, tally = values(pq.read_table(path, columns=ORBITAL))
            arrays.append(block)
            counts.update(tally)
        results[source] = dict(**quantization(np.concatenate(arrays)), **counts, files=len(arrays))
    distance = np.array(water["pcq-b3lyp"]["xyz"]) - water["pcq-pm6"]["xyz"]
    if np.linalg.norm(distance, axis=1).max() > 1e-5:
        raise ValueError("Worked example geometries differ")
    return dict(
        sources=results,
        example=water,
        water_max_site_offset_angstrom=float(np.linalg.norm(distance, axis=1).max()),
        grid_ev=RESOLUTION,
        tolerance_ev=1e-8,
        inputs=objects_used,
        references=REFERENCES,
    )


def pair_gaps(path):
    """One channel only. Keep open-shell and missing channels out of this scalar example."""
    t = pq.read_table(
        path, columns=["split", "group", "b3lyp_gap_native", "pm6_gap_native", "multiplicity"]
    )
    good = t["multiplicity"].to_numpy() == 1
    for k in ("pm6_gap_native", "b3lyp_gap_native"):
        good = good & (pc.list_value_length(t[k]).fill_null(0).to_numpy() == 1)
    t = t.filter(good)
    x, y = [pc.list_flatten(t[k]).to_numpy() for k in ("pm6_gap_native", "b3lyp_gap_native")]
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite orbital gap")
    return t, np.stack((x, y), axis=1)


def calibration(folder):
    info = folder / "manifest.json"
    proven = json.loads(info.read_bytes())
    arrays = defaultdict(list)
    families = defaultdict(set)
    for rel, record in sorted(proven["files"].items()):
        split = rel.split("/")[0]
        path = folder / rel
        if split not in ("train", "validation", "test") or digest(path) != record["sha256"]:
            raise ValueError("Unexpected comparison partition")
        t, block = pair_gaps(path)
        if len(t):
            if t["split"].unique().to_pylist() != [split]:
                raise ValueError("Mixed comparison split")
            families[split].update(t["group"].unique().to_pylist())
            arrays[split].append(block)
    if set(arrays) != {"train", "validation", "test"} or any(
        split_for(g) != part for part, groups in families.items() for g in groups
    ):
        raise ValueError("Wrong assignment of compositions")
    return dict(
        source=digest(info),
        counts=proven["counts"],
        **baseline({k: np.concatenate(v) for k, v in arrays.items()}, families),
    )


def baseline(blocks, groups):
    x, y = blocks["train"].T
    slope, offset = np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0]
    mean = float(y.mean())
    results = {}
    for split, data in blocks.items():
        a, b = data.T
        if not np.isfinite(data).all() or not len(a):
            raise ValueError("Bad pair measurements")
        stats = {}
        for method, pred in (("unchanged", a), ("constant", mean), ("linear", a * slope + offset)):
            err = b - pred
            stats[method] = dict(
                mae_ev=float(np.abs(err).mean()),
                rmse_ev=float(np.sqrt(np.square(err).mean())),
                median_absolute_error_ev=float(np.median(np.abs(err))),
                fraction_within_0p5_ev=float((np.abs(err) <= 0.5).mean()),
            )
        results[split] = dict(n=len(a), compositions=len(groups[split]), methods=stats)
    return dict(
        subset="multiplicity one, one orbital channel in both calculations, finite gaps",
        fit=dict(slope=float(slope), offset_ev=float(offset), train_mean_ev=mean),
        scores=results,
    )
