"""Profile sparse coordinate updates on existing Shims starts.

Build two private libraries in scratch. Neither library replaces any installed
kernel. Match every floating-point word in every output row before reporting time.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from atompile import guide, shim_game, shim_results
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import dynamics
from nanollm.transmission import torque
from nanollm.workshop import drive_replay
from nanollm.workshop import tooth_rows as rows

ROOT = Path(__file__).resolve().parents[2] / "src/nanollm"
FILES = ("gears/contact.c", "gears/trajectory.c", "transmission/chain.c", "transmission/torque.c")
HEADER = Path(__file__).with_name("active_rotation.h")
OPTIONS = ["-O3", "-std=c11", "-fPIC", "-shared", "-Wall", "-Wextra"]
PARAMS = {"train": dict(pitches=16, dt=0.02), "resolution": dict(pitches=16, dt=0.005)}
DRIVES = {"speed": (dynamics, "advance"), "torque": (torque, "torque_pair")}


def replace(src, a, b):
    if src.count(a) != 1:
        raise ValueError("Unexpected kernel source. Inspect original before testing.")
    return src.replace(a, b)


def alternate(paths, header):
    """Change only the set of coordinates materialized between neighbor rebuilds."""
    result = dict(paths)
    src = result["gears/trajectory.c"]
    changes = [
        (
            "int n;\n    double radius;",
            "int n;\n    int used, *active;\n    unsigned char *marked;\n    double radius;",
        ),
        (
            "    r->atoms = malloc",
            """    r->used=0;
    r->active=malloc((size_t)n*sizeof(int));
    r->marked=calloc((size_t)n,sizeof(unsigned char));
    if (!r->active || !r->marked) return 1;
    r->atoms = malloc""",
        ),
        ("    free(r->atoms);", "    free(r->active); free(r->marked);\n    free(r->atoms);"),
        ("// Inputs after xyz", header + "\n// Inputs after xyz"),
        (
            """        turn(&ctx.a,alpha);
        turn(&ctx.b,beta);""",
            "",
        ),
        (
            """        if(!m || fabs(alpha-ctx.last_a)*ctx.a.radius+fabs(beta-ctx.last_b)*ctx.b.radius>=skin) {
            if(rebuild(&ctx,alpha,beta)) goto cleanup;
        }""",
            """        int refresh = !m || fabs(alpha-ctx.last_a)*ctx.a.radius+fabs(beta-ctx.last_b)*ctx.b.radius>=skin;
        if(turn_neighbors(&ctx,alpha,beta,refresh)) goto cleanup;""",
        ),
    ]
    for a, b in changes:
        src = replace(src, a, b)
    result["gears/trajectory.c"] = src
    chain = result["transmission/chain.c"]
    chain = replace(
        chain,
        """    turn(&g->a,theta);
    turn(&g->b,phi);""",
        "",
    )
    result["transmission/chain.c"] = replace(
        chain,
        "(first || bound>=skin) && rebuild(g,theta,phi)",
        "turn_neighbors(g,theta,phi,first || bound>=skin)",
    )
    return result


def build(root, sources, cc):
    for name, data in sources.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            f.write(data)
    result = {}
    for name, (module, fun) in DRIVES.items():
        file = "gears/trajectory.c" if name == "speed" else "transmission/torque.c"
        dest = root / (name + ".so")
        subprocess.run([cc, *OPTIONS, file, "-lm", "-o", dest.name], cwd=root, check=True)
        fn = getattr(ctypes.CDLL(str(dest.resolve())), fun)
        fn.argtypes = module.integrator().argtypes
        fn.restype = ctypes.c_int
        result[name] = fn
    return result


def trace(out, n):
    if type(n) is not int or not 1 <= n <= len(out) or not np.isfinite(out[:n]).all():
        raise ValueError("Bad trace length or nonfinite outputs")
    return hashlib.sha256(memoryview(out[:n])).hexdigest()


def speedup(results):
    """Sum the per-start median CPU times, preserving the distribution of lengths."""
    if not results:
        return None
    totals = {}
    for mode in ("original", "active"):
        for clock in ("thread", "wall"):
            samples = [row[mode][clock] for row in results]
            if any(
                not group
                or any(type(t) is not int or t <= 0 or not math.isfinite(t) for t in group)
                for group in samples
            ):
                raise ValueError("Invalid timing")
            times = [statistics.median(group) for group in samples]
            totals[mode + "_" + clock + "_s"] = math.fsum(times) / 1e9
    return {
        **totals,
        "cpu_speedup": totals["original_thread_s"] / totals["active_thread_s"],
        "steps": sum(x["steps"] for x in results),
        "launches": len(results),
        "trace_values": sum(x["values"] for x in results),
    }


def compare(a, b, runs, flip, **labels):
    """Intercept one invocation of the original Python to C boundary, in this process only."""
    sample = dict(**labels)

    def execute(na, xyz, nb, uvw, p, steps, result):
        if "steps" in sample:
            raise ValueError("Expected one integration")
        args = (na, xyz, nb, uvw, p)
        sample.update(requested=steps, atoms=na + nb)
        sums = {}
        # Warm up both entry points, including the scratch buffers, equally.
        for call in (a, b):
            m = min(steps, 256)
            result[: m + 1].fill(np.nan)
            trace(result[: m + 1], call(*args, m, result))
        for name in ("original", "active"):
            sample[name] = dict(wall=[], thread=[])
        for t in range(runs):
            calls = [("original", a), ("active", b)]
            if (t + flip) % 2:
                calls.reverse()
            for name, fn in calls:
                result.fill(np.nan)
                begin = time.perf_counter_ns()
                start = time.thread_time_ns()
                n = fn(*args, steps, result)
                thread = time.thread_time_ns() - start
                elapsed = time.perf_counter_ns() - begin
                sample[name]["thread"].append(thread)
                sample[name]["wall"].append(elapsed)
                stamp = trace(result, n)
                prior = sums.setdefault("first", (n, stamp))
                if prior != (n, stamp):
                    raise ValueError(f"Different floating-point histories at {labels}")
        sample.update(steps=n - 1, values=n * result.shape[1], sha256=stamp)
        return n

    return execute, sample


def starts(db, site, letter, panel):
    """Use the same preparation and archived verdicts as nanollm drives."""
    game_id = f"{panel}.{site:04d}"
    row = next((x for x in shim_results.rows(db, "games", panel) if x["id"] == game_id), None)
    if not row:
        raise ValueError("Expected a training installation in the selected panel")
    shim_results.check_game(row)
    j = shim_game.CODES.index(letter)
    design, stress = drive_replay.request(shim_game.request(row, letter))
    return design, stress, row["passed"][j]


def run(db, sites, letters, panels, runs, cc):
    if type(runs) is not int or not 1 <= runs <= 12:
        raise ValueError("Use 1 to 12 timing rounds")
    if not sites or any(type(i) is not int or i not in range(4, 132) for i in sites):
        raise ValueError("Use Shims training sites 4 to 131")
    for options, allowed in ((sites, range(4, 132)), (letters, shim_game.CODES), (panels, PARAMS)):
        if not options or set(options) - set(allowed) or len(set(options)) != len(options):
            raise ValueError("Invalid or duplicate inputs")
    sources = {k: (ROOT / k).read_text() for k in FILES}
    results, unseated = [], []
    with tempfile.TemporaryDirectory(prefix="atom-rotation-") as work:
        before = build(Path(work) / "original", sources, cc)
        after = build(Path(work) / "active", alternate(sources, HEADER.read_text()), cc)
        for panel in panels:
            spec = PARAMS[panel]
            for i in sites:
                seen = set()
                for letter in letters:
                    design, site, bits = starts(db, i, letter, panel)
                    if design in seen:
                        continue
                    seen.add(design)
                    for d, (drive, (module, _)) in enumerate(DRIVES.items()):
                        for k, case in enumerate(site.trials()):
                            wrap, item = compare(
                                before[drive],
                                after[drive],
                                runs,
                                len(results) % 2,
                                site=i,
                                move=letter,
                                panel=panel,
                                drive=drive,
                                case=shim_game.CASES[k],
                            )
                            with patch.object(module, "integrator", return_value=wrap):
                                record = rows.launch(design, case, spec, drive)
                            if bool(bits[4 * d + k]) != record["admissible"]:
                                raise ValueError("Different verdict from the public Shims table")
                            item.update(status=record["status"], passed=record["admissible"])
                            if record["status"] == "unseated":
                                if "steps" in item:
                                    raise ValueError("Unexpected unseated trajectory")
                                unseated.append(item)
                            else:
                                if item["steps"] != record["steps"]:
                                    raise ValueError("Different trajectory duration")
                                results.append(item)
                        print(panel, i, letter, drive, len(results), "matches", flush=True)
    hardware = dict(
        cpu=platform.machine(),
        compiler=subprocess.check_output([cc, "--version"], text=True).splitlines()[0],
        flags=OPTIONS,
        platform=platform.system(),
    )
    return dict(
        benchmark="shims-rotation-v1",
        manifest=db.sha256,
        sources={
            **{k: digest(ROOT / k) for k in FILES},
            HEADER.name: digest(HEADER),
            Path(__file__).name: digest(Path(__file__)),
        },
        inputs=dict(sites=sites, letters=letters, panels=panels, rounds=runs),
        host=hardware,
        summary=speedup(results),
        panels={p: speedup([v for v in results if v["panel"] == p]) for p in panels},
        by_drive={d: speedup([v for v in results if v["drive"] == d]) for d in DRIVES},
        unseated=unseated,
        records=results,
    )


def identity(doc):
    """Keep every trace and request binding, drop only times and timing summaries."""
    body = {k: v for k, v in doc.items() if k not in ("summary", "panels", "by_drive", "records")}
    body["records"] = [
        {k: v for k, v in q.items() if k not in ("original", "active")} for q in doc["records"]
    ]
    results = doc["records"]
    for row in results:
        for mode in ("original", "active"):
            if set(row[mode]) != {"thread", "wall"} or any(
                len(v) != doc["inputs"]["rounds"] for v in row[mode].values()
            ):
                raise ValueError("Invalid round count")
    panels = {p: speedup([r for r in results if r["panel"] == p]) for p in doc["inputs"]["panels"]}
    drives = {d: speedup([r for r in results if r["drive"] == d]) for d in DRIVES}
    if doc["summary"] != speedup(results) or doc["panels"] != panels or doc["by_drive"] != drives:
        raise ValueError("Changed timing summary")
    return body


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=shim_game.DIRECTORY)
    p.add_argument("--sites", nargs="+", type=int, default=[4])
    p.add_argument("--letters", nargs="+", choices=list(shim_game.CODES), default=["E"])
    p.add_argument("--panels", nargs="+", choices=list(PARAMS), default=list(PARAMS))
    p.add_argument("--rounds", type=int, default=2)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--record", type=Path)
    group.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.record and (a.record.exists() or a.record.is_symlink()):
        p.error("Use a fresh report path")
    db = Snapshot(a.archive, sha256=guide.read()["editions"]["shims"]["manifest"])
    report = run(db, a.sites, a.letters, a.panels, a.rounds, os.environ.get("CC", "cc"))
    checked = identity(report)
    if a.verify and checked != identity(json.loads(a.verify.read_bytes())):
        raise ValueError("Changed benchmark inputs or trajectories")
    if a.record:
        with a.record.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print(report["summary"], report["panels"])


if __name__ == "__main__":
    main()
