"""Attach actual loads and starts to the published Split Paths route table."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from atompile import split_drive as drive
from atompile.fetch import digest

if __package__:
    from . import gallery_splits as gallery
else:
    import gallery_splits as gallery

m, s = gallery.m, gallery.s
w = m.window
PREFIX = b"window.nanoSplitGrades = "
OUTPUT = Path("site/split-results.js")
REPORT = Path("reports/gallery-split-results.json")
DIAGRAMS = "e49c18c98e01e78d42a14e882a344095486d8773a290ad8f9a0e3633076d105c"
PROOF = "7d8a1573bac6dd846c9e6d7242d8e085834da2da1cc56125b6dc15f3b5c3b2f6"
LIMIT = 300_000


def timing(row):
    """Resolve the signed pass set only when its counts agree with the report."""
    directions = ("cold_forward", "cold_reverse")
    grades = [[[drive.light.ARM, j, k] not in row["misses"] for j in range(16)] for k in directions]
    accepted = [sum(a) for a in grades]
    count = sum(accepted)
    if (
        row["attempts"] != 32
        or len(row["misses"]) != 32 - count
        or count != row["passing"]
        or not count <= row["first"] <= 32
        or dict(zip(directions, accepted, strict=True)) != row["passes_by_direction"]
        or row["two_way"] != sum(all(a) for a in zip(*grades, strict=True))
    ):
        raise ValueError("Inconsistent drive grades")
    return {
        k: row[k] for k in ("passing", "two_way", "mean_eV_per_kDa", "first", "disagreements")
    } | {"grades": grades}


def interval_table(name, body, grades, mass):
    """Pair a complete drive with its three uninterrupted 672 ps intervals."""
    directions = ("cold_forward", "cold_reverse")
    steps = ("5fs", "1.25fs")
    records = {}
    for row in body:
        wheel, arm, j, dt = row["key"]
        if (
            wheel != name
            or arm != "chosen"
            or dt not in steps
            or type(j) is not int
            or not 0 <= j < 16
            or (dt, j) in records
            or set(row["rows"]) != set(directions)
        ):
            raise ValueError("Changed start")
        signed = []
        for key in directions:
            trial = row["rows"][key]
            if trial is None or "startup" not in trial or len(trial["later"]) != 2:
                raise ValueError("Missing interval")
            intervals = []
            for part in [trial["startup"], *trial["later"]]:
                r = part["result"]
                if (
                    r["status"] != "completed"
                    or r["elapsed_ps"] != 672
                    or r["steps"] != (134400 if dt == "5fs" else 537600)
                ):
                    raise ValueError("Incomplete motion on a measured wheel")
                rate = r["late_throughput"]
                failures = [] if 0.9 <= rate <= 1.1 else ["settled"]
                supply = r["positive_work_ev"] + max(0.0, -r["delta_energy_ev"])
                if (
                    r["admissible"] != (not failures)
                    or r["failures"] != failures
                    or not 0 <= supply <= 80
                ):
                    raise ValueError("A different cause of failure")
                intervals.append([rate, r["load_work_ev"], supply])
            signed.append(intervals)
        records[dt, j] = signed
    if len(records) != 32:
        raise ValueError("Missing launch")
    data = []
    credit = []
    for i in range(2):
        series = []
        for j in range(16):
            pair = [records[t, j][i] for t in steps]
            ok = all(0.9 <= row[0] <= 1.1 for band in pair for row in band)
            if grades["grades"][i][j] != ok:
                raise ValueError("Different start decision")
            credit.append(
                min(math.fsum(row[1] for row in band) / 3 for band in pair) if ok else 0.0
            )
            series.append(pair)
        data.append(series)
    if math.fsum(credit) / 32 * 1e6 / mass != grades["mean_eV_per_kDa"]:
        raise ValueError("Different work credits")
    return data


def attach(d, output):
    child = d["drive"]["panel"]["selected"]
    if child != "split-e5fe5d9e31f1" or w.PARENT != "grown-032":
        raise ValueError("Unfamiliar comparison")
    for k, path, name, mass in (
        ("drive", drive.RAW, child, d["drive"]["panel"]["mass_mDa"]),
        ("earlier", Path("reports/light-drive-evolved.json.gz"), w.PARENT, drive.light.MASS),
    ):
        if path.is_symlink() or digest(path) != d[k]["archive"]:
            raise ValueError("Changed launch archive")
        with gzip.open(path) as stream:
            raw = json.loads(stream.read(12_000_001))
            if stream.read(1):
                raise ValueError("Unexpected drive file size")
        motion = output[name]["motion"]
        motion["intervals"] = interval_table(
            name, raw[child] if k == "drive" else raw, motion, mass
        )


def directions(v, torque, mass):
    w.outcomes(v, torque, mass)
    fields = ("load", "actual_pN_nm", "along_mdeg", "status", "valid", "returns", "passed")
    return [{k: v["directions"][t][k] for k in fields} for t in w.TAGS]


def scores(board, d, h):
    if (
        h["search"] != gallery.SEARCH
        or h["parents"] != gallery.PREVIOUS
        or board["tags"] != list(w.TAGS)
    ):
        raise ValueError("Different search history")
    budget = w.roster(d["neighbors"], d["search"])
    extra = d["window"]
    panel = drive.panel(d["search"], d["forces"], w.PARENT)
    run = d["drive"]
    if (
        panel != run["panel"]
        or run["reference_result"] != d["earlier"]["result"]
        or set(run["results"]) != set(panel["measure"])
        or extra["mass_mDa"] != budget
        or w.grade(budget, extra["results"]) != extra["decision"]
    ):
        raise ValueError("Changed measured panel")
    inventory = {x[0]: x for x in board["shapes"]}
    selected = panel["selected"]
    output = {}
    for name in (*s.STARTS, *d["search"]["jobs"]):
        trial = d["parents"] if name in s.STARTS else d["forces"]
        item = trial["results"][name]
        key = trial["drawings"][name]["carbon_sha256"]
        mass = board["formulas"][inventory[key][5] + 1][3]
        if name in s.STARTS:
            if key != board["shapes"][board["parents"][name]["index"]][0]:
                raise ValueError("Different parent")
        elif key != d["search"]["jobs"][name]["carbon_sha256"]:
            raise ValueError("Different wheel")
        levels = {"middle": directions(item, w.PHASES["middle"], mass)}
        if name in budget:
            if extra["results"]["middle"][name] != item or budget[name] != mass:
                raise ValueError("Different nominal data")
            for k in w.NEW:
                levels[k] = directions(extra["results"][k][name], w.PHASES[k], mass)
        stats = run["reference_result"] if name == w.PARENT else run["results"].get(name)
        motion = None
        if stats is not None:
            if stats["static"] != item["successes"] or stats["joint_pass"] != (
                item["passed"] and stats["motion"]["passing"] == 32
            ):
                raise ValueError("Different combined grade")
            motion = timing(stats["motion"])
        output[name] = dict(carbon_sha256=key, levels=levels, motion=motion)
    attach(d, output)
    for branch in board["branches"]:
        for slot, name in branch["nominations"].values():
            if output[name]["carbon_sha256"] != board["shapes"][branch["rows"][slot - 1][1]][0]:
                raise ValueError("Unrecognized wheel nomination")
    if (
        len(output) != 21
        or sum(len(v["levels"]) for v in output.values()) != 29
        or len({v["carbon_sha256"] for v in output.values()}) != len(output)
    ):
        raise ValueError("Missing wheel or force test")
    return dict(
        version="gallery-split-results-1", wheels=output, selected=selected, search=h["search"]
    )


def build(forces, window, motion):
    checks = {str(gallery.OUTPUT): DIAGRAMS, str(gallery.REPORT): PROOF}
    gallery.wheels.checked(checks)
    d, h, _ = gallery.archive.plans()
    if (h["forces"], h["window"], h["drive"]) != (forces, window, motion):
        raise ValueError("Different result digests")
    body = gallery.wheels.c.material(gallery.OUTPUT, gallery.PREFIX)
    result = scores(body, d, h)
    sources = gallery.archive.sources()
    result["sources"] = {
        **checks,
        str(drive.RAW): d["drive"]["archive"],
        "reports/light-drive-evolved.json.gz": d["earlier"]["archive"],
        **{str(sources[file + ".json"]): h[k] for k, file in m.PLANS.items()},
    }
    gallery.wheels.checked(result["sources"])
    raw = PREFIX + gallery.wheels.c.encode(result).strip() + b";\n"
    if len(raw) > LIMIT or b"<" in raw:
        raise ValueError("Unexpected size or markup")
    table = list(result["wheels"].values())
    note = dict(
        version=1,
        program=digest(Path(__file__)),
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        sources=result["sources"],
        wheels=len(table),
        signed=8 * sum(len(r["levels"]) for r in table),
        starts=32 * sum(r["motion"] is not None for r in table),
        selected=result["selected"],
    )
    return raw, gallery.wheels.c.encode(note)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for phrase in ("forces", "window", "motion"):
        p.add_argument("--" + phrase, required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    raw, note = build(a.forces, a.window, a.motion)
    gallery.wheels.c.prior.movie.once(OUTPUT, raw, a.verify)
    gallery.wheels.c.prior.movie.once(REPORT, note, a.verify)
    print(digest(OUTPUT), digest(REPORT), len(raw), flush=True)


if __name__ == "__main__":
    main()
