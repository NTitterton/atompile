"""Read a Moving Contacts build without the electronic solvers and regrade the decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from check_release import verify_files

from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot

CHOICES = ("stay", "away", "toward")
PROBES = ("check_away", "check_toward")
METHODS = ("airebo", "xtb", "pbe")


def load(table, part):
    for b in table.batches(part, "diagnostic", batch_size=256):
        yield from b.to_pylist()


def close(x, y, eps=1e-10):
    if not np.allclose(x, y, rtol=0, atol=eps):
        raise ValueError("Numerical discrepancy")


def collect(t, ref):
    data = {}
    for j, r in enumerate(load(t, "fragments")):
        name = r["contact"]
        x = np.asarray(r["positions_angstrom"], dtype="<f8")
        h, c, b = [r[k] for k in ("center", "parent", "bushing")]
        basis = np.asarray(r["basis"])
        norms = np.linalg.norm(x - x[h], axis=1)
        order = r["first_eight"]
        if (
            r["geometry"] != j
            or not np.isfinite(x).all()
            or x.shape != (57, 3)
            or r["sha256"] != hashlib.sha256(name.encode() + x.tobytes()).hexdigest()
            or [h, c, b] != ref[name]["center"]
            or r["atomic_numbers"] != ref[name]["numbers"]
            or r["bond_index"] != ref[name]["edges"]
            or len(order) != 8
            or len(set(order)) != 8
            or max(order) >= 32
            or r["native"] != 32
        ):
            raise ValueError("Failed to identify a capped structure")
        close(norms[order], np.sort(norms)[1:9], 1e-7)
        close(basis.T @ basis, np.eye(3))
        close(np.linalg.det(basis), 1)
        close((x[order[0]] - x[h]) @ basis, [norms[order[0]], 0, 0], 1e-7)
        close((x[h] - x[b]) / norms[b], r["move_unit"])
        if j in data:
            raise ValueError("Repeated geometry")
        data[j] = r
    return data


def observations(t, frags):
    obs = list(load(t, "motion"))
    ids = set()
    fd = set()
    pbe = set()
    order = []
    for i, r in enumerate(obs):
        j = r["geometry"]
        q = frags[j]
        h, b, c = q["center"], q["bushing"], q["parent"]
        x = np.asarray(q["positions_angstrom"])
        f = np.asarray(r["machine_forces_ev_a"])
        prim = r["plan"] in ("warm-a", "warm-b") and r["time_ps"] > 0 and r["stage"] == "driven"
        mid = r["stage"] == "driven" and r["time_ps"] == 3
        selected = (
            mid
            and prim
            and r["study"] in ("search", "opened")
            and r["design"] == "trim_league_uncut"
        )
        unique = (r["frame"], r["contact"])
        if unique in ids or (
            r["observation"],
            r["frame"],
            r["contact"],
            r["primary"],
            r["midpoint"],
            r["pbe"],
        ) != (i, i // 2, q["contact"], prim, mid, selected):
            raise ValueError("Unexpected observation, condition or study")
        ids.add(unique)
        if mid:
            fd.add(j)
        if selected:
            pbe.add(j)
        if r["step"] == 0:
            order.append(r["frame"])
        if (
            (r["checkpoint_sha256"] is None) != (r["step"] == 0)
            or f.shape != (32, 3)
            or len(set(r["native_index"])) != 32
            or len(r["cut_index"]) != 25
        ):
            raise ValueError("Bad native mapping")
        close(float(f[h] @ q["move_unit"]), r["machine_projection_ev_a"])
        close(np.linalg.norm(x[h] - x[b]), r["bushing_gap_angstrom"])
        close(np.linalg.norm(x[h] - x[c]), r["parent_gap_angstrom"])
    if (
        len(ids) != 5008
        or len(set(order)) != 64
        or len(pbe) != 8
        or len(fd) != 72
        or {r["geometry"] for r in obs} != set(frags)
    ):
        raise ValueError("Missing observations")
    return obs, fd, pbe


def verify_parent(parent, frags, obs):
    cols = [
        "study",
        "design",
        "driver_count",
        "pair_sha256",
        "source_index",
        "reference_index",
        "atomic_numbers",
        "bond_index",
        "bushing",
    ]
    topology = {}
    for b in parent.batches("mobile_topology", "diagnostic", columns=cols):
        for r in b.to_pylist():
            r["edges"] = {tuple(sorted(v)) for v in r["bond_index"]}
            topology[r["study"], r["design"]] = r
    if len(topology) != 14:
        raise ValueError("Missing assemblies")
    fields = [
        "study",
        "design",
        "pair_sha256",
        "plan",
        "stage",
        "step",
        "time_ps",
        "checkpoint_sha256",
    ]
    cols = [*fields, "positions_angstrom", "forces_ev_angstrom"]
    i = 0
    for b in parent.batches("mobile_frames", "diagnostic", columns=cols, batch_size=8):
        for n, f in enumerate(b.select(fields).to_pylist()):
            tp = topology[f["study"], f["design"]]
            x, force = [b[name][n].values.flatten().to_numpy().reshape(-1, 3) for name in cols[-2:]]
            for r in obs[2 * i : 2 * i + 2]:
                q = frags[r["geometry"]]
                keep = r["native_index"]
                cuts = r["cut_index"]
                cap = np.asarray(cuts)
                if (
                    r["frame"] != i
                    or any(f[k] != r[k] for k in fields)
                    or tp["pair_sha256"] != f["pair_sha256"]
                    or any(
                        min(v) < tp["driver_count"] or tuple(sorted(v)) not in tp["edges"]
                        for v in cuts
                    )
                    or min(keep) < tp["driver_count"]
                    or [tp["reference_index"][k] for k in keep] != r["native_cad_index"]
                    or [tp["atomic_numbers"][j] for j in keep] != q["atomic_numbers"][:32]
                    or tp["source_index"][keep[q["center"]]] + 4518 != int(q["contact"][1:])
                    or not tp["bushing"][keep[q["bushing"]]]
                    or tp["bushing"][keep[q["parent"]]]
                ):
                    raise ValueError("Not the original frame and contact")
                for a, z in q["bond_index"]:
                    if z < 32:
                        if tuple(sorted([keep[a], keep[z]])) not in tp["edges"]:
                            raise ValueError("Missing original edge")
                    elif cap[z - 32, 0] != keep[a]:
                        raise ValueError("Incorrect cap anchor")
                delta = x[cap[:, 1]] - x[cap[:, 0]]
                caps = x[cap[:, 0]] + 1.095 * delta / np.linalg.norm(delta, axis=1)[:, None]
                close(np.vstack((x[keep], caps)), q["positions_angstrom"])
                close(force[keep], r["machine_forces_ev_a"], 0)
                h = keep[q["center"]]
                d = np.linalg.norm(x - x[h], axis=1)
                close(
                    d[np.asarray(keep)[q["first_eight"]]],
                    np.sort(np.partition(d, 8)[:9])[1:],
                    1e-7,
                )
            i += 1
    if i * 2 != len(obs):
        raise ValueError("Wrong motion sample count")
    return i


def measured(t, frags, mid, pbe):
    points = defaultdict(dict)
    vectors = 0
    count = Counter()
    failures = []
    for r in load(t, "measurements"):
        m, j, c = r["method"], r["geometry"], r["choice"]
        q = frags[j]
        raw = json.loads(r["extra_json"])
        raw["status"] = r["status"]
        for k in ("energy_ev", "force_ev_a", "projected_ev_a"):
            if r[k] is not None:
                raw[k] = r[k]
        sig = hashlib.sha256(json.dumps(raw, sort_keys=True, allow_nan=False).encode()).hexdigest()
        shifts = dict(stay=0.0, away=0.01, toward=-0.01, check_away=1e-5, check_toward=-1e-5)
        if sig != r["result_sha256"] or r["shift_angstrom"] != shifts[c] or c in points[m, j]:
            raise ValueError("Unexpected or duplicate energy measurement")
        valid = r["status"] == "computed"
        if not valid:
            if r["status"] != "failed" or r["energy_ev"] is not None:
                raise ValueError("Unexpected failure")
            failures.append([m, j, c])
        else:
            count[m] += 1
        grad = valid and (c == "stay" or m != "pbe" and c in CHOICES)
        if grad != (r["force_ev_a"] is not None) or grad != (r["projected_ev_a"] is not None):
            raise ValueError("Missing force")
        if grad:
            arr = np.asarray(r["force_ev_a"])
            if arr.shape != (57, 3) or not np.isfinite(arr).all():
                raise ValueError("Invalid vector array")
            close(arr[q["center"]] @ q["move_unit"], r["projected_ev_a"])
            vectors += 57
        points[m, j][c] = (r["energy_ev"], r["projected_ev_a"])
    targets = {}
    for m in METHODS:
        for j in pbe if m == "pbe" else frags:
            record = points[m, j]
            small = j in mid and m != "pbe"
            if set(record) != set(CHOICES + (PROBES if small else ())):
                raise ValueError("Incomplete calculation grid")
            e = [record[c][0] for c in CHOICES]
            if None in e:
                continue
            diff = None
            if small and all(record[c][0] is not None for c in PROBES):
                diff = (record["check_toward"][0] - record["check_away"][0]) / 0.00002
            targets[m, j] = (e, record["stay"][1], diff)
    if len(points) != 2 * len(frags) + len(pbe):
        raise ValueError("Extra measurements")
    return targets, dict(points=dict(count), failed=failures, force_vectors=vectors)


def verify_questions(t, frags, targets, models):
    seen = set()
    prompts = Counter()
    declared = {}
    labels = defaultdict(set)
    for r in load(t, "questions"):
        m, j = r["method"], r["geometry"]
        q = frags[j]
        e, p, fd = targets[m, j]
        best = e.index(min(e))
        lines = r["prompt"].splitlines()
        if (
            (m, j) in seen
            or r["choice"] != CHOICES[best]
            or r["answer"] != "ABC"[best]
            or len(lines) != 65
            or models[m] not in lines[0]
            or f"Only H {q['center']} " not in lines[1]
            or any(f"C {q['bushing']}." not in lines[i] for i in (1, -3, -2))
        ):
            raise ValueError("Changed decision or prompt")
        seen.add((m, j))
        sig = hashlib.sha256(r["prompt"].encode()).hexdigest()
        prompts[sig] += 1
        labels[sig].add(r["answer"])
        pair = (r["copies"], r["conflicting"])
        if sig != r["prompt_id"] or declared.setdefault(sig, pair) != pair:
            raise ValueError("Modified prompt grouping")
        if (
            e != [r[k + "_ev"] for k in CHOICES]
            or p != r["projected_ev_a"]
            or fd != r["finite_difference_ev_a"]
        ):
            raise ValueError("Energies or force disagree")
        close(np.array(e[1:]) - e[0], [r["away_delta_ev"], r["toward_delta_ev"]], 0)
        coords = []
        for i, line in enumerate(lines[4:61]):
            index, z, *values = line.split()
            if int(index) != i or z != {1: "H", 6: "C"}[q["atomic_numbers"][i]] or len(values) != 3:
                raise ValueError("Wrong prompt atomic order")
            coords.append(list(map(int, values)))
        x = np.asarray(q["positions_angstrom"])
        close(np.asarray(coords) / 10000, (x - x[q["center"]]) @ q["basis"], 5.0001e-5)
    if any(declared[s] != (n, len(labels[s]) > 1) for s, n in prompts.items()):
        raise ValueError("Incorrect prompt count or label conflict")
    if seen != set(targets):
        raise ValueError("Lost questions")
    return len(seen), len(prompts)


def criterion(obs, targets):
    out = []
    matches = 0
    for r in obs:
        j = r["geometry"]
        if not r["primary"] or ("airebo", j) not in targets or ("xtb", j) not in targets:
            continue
        a, b = [targets[name, j][0] for name in ("airebo", "xtb")]
        choice = a.index(min(a))
        matches += int(choice == b.index(min(b)))
        out.append(b[choice] - min(b))
    return dict(n=len(out), mean_regret_ev=math.fsum(out) / len(out), agree=matches)


def run(folder, pin, parent=None):
    t = Snapshot(folder, sha256=pin)
    verify_files(folder, pin)
    details = folder / "provenance"
    ref = json.loads((details / "fragments.json").read_bytes())
    cfg = json.loads((details / "study.json").read_bytes())
    summary = json.loads((details / "summary.json").read_bytes())
    models = {m: v["plan"]["solver"]["model"] for m, v in summary["measurements"].items()}
    frags = collect(t, ref)
    obs, mid, pbe = observations(t, frags)
    result = dict(sha256=pin, fragments=len(frags), observations=len(obs), midpoints=len(mid))
    if parent is not None:
        result["parent_frames"] = verify_parent(
            Snapshot(parent, sha256=cfg["snapshot"]), frags, obs
        )
    targets, stats = measured(t, frags, mid, pbe)
    questions, prompts = verify_questions(t, frags, targets, models)
    primary = criterion(obs, targets)
    if any(v != summary["primary"]["controls"]["airebo"][k] for k, v in primary.items()):
        raise ValueError("Primary result changed")
    return dict(**result, **stats, questions=questions, distinct_prompts=prompts, primary=primary)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    a.add_argument("--sha256", required=True)
    a.add_argument("--parent", type=Path)
    a.add_argument("--out", type=Path)
    p = a.parse_args()
    if p.out and any(
        x and p.out.resolve().is_relative_to(x.resolve()) for x in (p.folder, p.parent)
    ):
        a.error("Use an output outside both datasets")
    result = run(p.folder, p.sha256, p.parent)
    if p.out:
        atomic_json(p.out, result)
    print(result)
