"""Export the actual two-restoration nominees, their elastic interaction terms and signed tests."""

from __future__ import annotations

import argparse
import hashlib
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from atompile import bridge_forces as trials
from atompile.fetch import digest
from nanollm.workshop import two_bridges as shape

if __package__:
    from . import gallery_pairs as wheels
else:
    import gallery_pairs as wheels

screen = trials.screen
b = trials.b
OUTPUT = Path("site/bridges.js")
REPORT = Path("reports/gallery-bridges.json")
RESULT = Path("reports/two-bridges.json")
RAW = Path("reports/two-bridges.json.gz")
PREFIX = b"window.nanoBridges = "
SIGNS = tuple(k + x for k in b.AXES for x in "+-")
PINS = {
    str(wheels.OUTPUT): "7b1ab59648839b6b267f9e0d0de1df446e93beb5956496c6eb20aa20767c6327",
    str(wheels.REPORT): "db454404bb3c6c42df4478134cb20b16fc31cb976efc03dd426a707f04aeeb55",
    "scripts/workshop/gallery_pairs.py": "67a10e34cc7479060281d49fd0ee227138f3f5266760e619a948afc097927479",
    str(b.INTERACTIONS): "5d6a65f2fbe215bd47f76ba10779014df6d5ae86cb07f7422eea826276a3518a",
    str(b.CONFIG): b.PIN,
}


def parents():
    wheels.checked(PINS)
    source = wheels.c.material(wheels.OUTPUT, wheels.PREFIX)
    wheels.checked(source["sources"])
    info = b.locked(PINS[str(b.INTERACTIONS)])
    f = info["features"]
    if (
        info["missing_terms"]
        or b.stamp(f) != b.SOURCE
        or source["axes"] != list(b.AXES)
        or source["torque"] != 1070
        or source["mass_mDa"] != b.MASSES[24]
        or source["cut"] + source["fill"] != [v[1] for v in f["chains"]]
    ):
        raise ValueError("Incompatible interaction inventory or parent")
    return source, info


def structure(data, rows):
    """Rebuild the nominated wheels in two ways and store only new cap positions."""
    f, old, driver, body, _, _ = shape.bank()
    arrays = wheels.unpack(data["stock"])
    if (
        old != data["old"]
        or wheels.rim_groups(body) != data["rim"]
        or wheels.verify_driver(wheels.Mesh(driver, body.base)) != data["driver_sha256"]
    ):
        raise ValueError("Different initial H16 pose or fixture")
    originals = {(a, b) for a, b, _ in data["caps"]}
    bank = {(a, b): v for a, b, v in data["caps"]}
    result = {}
    for name, job in rows.items():
        level, paths = job["level"], job["paths"]
        if name != screen.identifier(level, job["index"]) or job["name"] != name:
            raise ValueError("Mismatched program")
        v, removed = shape.drawing(level, paths)
        if (
            job["carbon_sha256"] != b.rf.cut.edge.stamp(removed)
            or job["caps"] != len(v.caps)
            or job["drift_A"] != v.checks["center_change_angstrom"]
            or set(removed) != set(b.edit(f, old, b.ids(f, level, paths)))
            or set(removed).intersection(x for ids in data["rim"] for x in ids)
        ):
            raise ValueError("Proposal differs from the tested design")
        z, x, e = wheels.c.pose(wheels.Mesh(driver, v.part))
        sha = wheels.fingerprint(z, x, e)
        for edge, pos in zip(v.caps.tolist(), x[len(v.retained) :], strict=True):
            if bank.setdefault(tuple(edge), pos.tolist()) != pos.tolist():
                raise ValueError("Different cap coordinates on a shared edge")
        wheels.reconstruct(arrays, bank, removed, sha)
        if len(z) != data["atoms"] + 24 - level:
            raise ValueError("Unexpected inventory")
        result[name] = dict(
            level=level,
            mass_mDa=b.MASSES[level],
            index=job["index"],
            atoms=len(z),
            bonds=len(e),
            sha256=sha,
            paths=paths,
            drift_A=job["drift_A"],
            carbon_sha256=job["carbon_sha256"],
        )
    if len({v["sha256"] for v in result.values()}) != len(rows):
        raise ValueError("Duplicate drawings")
    return result, [[i, j, bank[i, j]] for i, j in sorted(set(bank) - originals)]


def terms(features, tensors, level, paths):
    """Use the recorded integer compliance corrections for eight singles and 28 pairs."""
    key = b.ids(features, level, paths)
    singles, pairs = tensors
    one = singles[list(key)]
    two = np.stack([pairs[i, j] for i, j in combinations(key, 2)])
    a = one.sum(0)
    both = a + two.sum(0)
    if any(
        not np.array_equal(actual, b.angular(features, x[None]))
        for actual, x in zip(
            b.factors(tensors, features, np.array([key], np.int64)), (a, both), strict=True
        )
    ):
        raise ValueError("Changed design approximation")

    def angles(shift):
        return [
            features["angles_mdeg"][sign] * float(np.clip(1 + shift[i // 2] / b.SCALE, 0.25, 4.0))
            for i, sign in enumerate(SIGNS)
        ]

    return dict(
        single=angles(a), pair=angles(both), single_terms=one.tolist(), pair_terms=two.tolist()
    )


def cases(job, reading):
    """Retain unresolved directions and distinguish an invalid measurement from a physical miss."""
    fallback = job["k_A2"] is None
    if (
        fallback != reading["fallback"]
        or reading["nominal_pN_nm"] != 1070
        or set(reading["directions"]) != set(SIGNS)
    ):
        raise ValueError("Wrong force table")
    checks = []
    for key in SIGNS:
        v = reading["directions"][key]
        valid = v["valid"]
        angle = v["along_mdeg"] if valid else None
        back = v["back"]
        if (
            v["load"] != (1070 if key[2] == "+" else -1070)
            or type(valid) is not bool
            or type(v["returns"]) is not bool
            or type(v["passed"]) is not bool
            or (
                valid
                and (
                    reading["zero"] != "resolved"
                    or v["status"] != "resolved"
                    or not math.isfinite(angle)
                )
            )
            or v["passed"] != (valid and v["returns"] and 20 <= angle <= 40)
            or (not valid and v["returns"])
            or (v["returns"] and (not back or not back["passes"][1]))
        ):
            raise ValueError("Inconsistent angular test")
        checks.append(
            dict(
                spring=None if fallback else v["estimate_mdeg"],
                force=angle,
                torque=v["actual_pN_nm"] if valid else None,
                valid=valid,
                passed=v["passed"],
                returned=v["returns"],
                status=v["status"],
                release=None if back is None else back["status"],
            )
        )
    if (
        reading["successes"] != sum(x["passed"] for x in checks)
        or reading["valid"] != sum(x["valid"] for x in checks)
        or reading["returned"] != sum(x["returned"] for x in checks)
        or reading["passed"] != (reading["successes"] == 8)
    ):
        raise ValueError("Changed outcome count")
    return checks


def assemble(data, info, jobs, ballots, results, sources):
    features = info["features"]
    tensors = b.arrays(info)
    rows, extra = structure(data, jobs)
    if (
        set(ballots) != {str(k) for k in b.LEVELS}
        or any(set(v) != {*trials.s.FORCE, "league-eight", "pair-eight"} for v in ballots.values())
        or set(rows) != set(results)
        or set(rows) != {k for vote in ballots.values() for k in vote.values()}
        or any(
            rows[name]["level"] != int(key)
            for key, vote in ballots.items()
            for name in vote.values()
        )
    ):
        raise ValueError("Unexpected ballot")
    for name, row in rows.items():
        tests = cases(jobs[name], results[name])
        change = terms(features, tensors, row["level"], row["paths"])
        k = jobs[name]["k_A2"]
        if k is not None:
            for i, test in enumerate(tests):
                predicted = features["angles_mdeg"][SIGNS[i]] * (
                    features["k_A2"][i // 2] / k[i // 2]
                )
                if not math.isclose(test["spring"], predicted, rel_tol=1e-13):
                    raise ValueError("Different spring estimate")
        row.update(**change, tests=tests, zero=results[name]["zero"])
    return dict(
        version=1,
        extra=extra,
        entries=rows,
        ballots=ballots,
        signs=list(SIGNS),
        parent=[features["angles_mdeg"][q] for q in SIGNS],
        torque=1070,
        scale=b.SCALE,
        driver=data["driver_sha256"],
        sources=sources,
    )


def build(pin):
    data, info = parents()
    result = b.read(RESULT, pin, 5_000_000)
    doc, f = screen.locked(result["screen"])
    ballots = trials.prepare(doc)
    jobs = doc["force_jobs"]
    if (
        result["version"] != "two-bridges-1"
        or result["protocol"] != b.PIN
        or result["jobs"] != jobs
        or result["choices"] != doc["picks"]
        or result["nominal_pN_nm"] != 1070
        or result["states"] != result["repeated"]
        or trials.grade(doc, result["drawings"], result["results"]) != result["decision"]
        or f != info["features"]
    ):
        raise ValueError("Changed physical assessment")
    sources = {
        **PINS,
        str(RESULT): pin,
        str(RAW): result["raw"],
        str(screen.REPORT): result["screen"],
        str(screen.RAW): doc["archive"],
        str(trials.s.PICKS): doc["picks"],
    }
    wheels.checked(sources)
    board = assemble(data, info, jobs, ballots, result["results"], sources)
    raw = PREFIX + wheels.c.encode(board).strip() + b";\n"
    if len(raw) > 350_000 or b"<" in raw:
        raise ValueError("Invalid gallery content")
    note = dict(
        version=1,
        program=digest(Path(__file__)),
        sources=sources,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        primary=doc["primary"],
        driver=board["driver"],
        distinct=len(jobs),
        nominations=30,
        tests=len(jobs) * 8,
        passed=result["decision"]["passes"],
        extra_caps=len(board["extra"]),
    )
    return raw, wheels.c.encode(note)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    raw, receipt = build(args.result)
    wheels.c.prior.movie.once(OUTPUT, raw, args.verify)
    wheels.c.prior.movie.once(REPORT, receipt, args.verify)
    print(digest(OUTPUT), digest(REPORT), len(raw))


if __name__ == "__main__":
    main()
