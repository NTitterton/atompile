"""Rebuild the feedback choices, replay the motion ledger and compare unseen installations."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import feedback as fb
import reducer_report as prior
import support_report as summary

from atompile.fetch import atomic_json, digest

NAME = "reducer-feedback"
REPORT = NAME + ".json"
READINGS = NAME + ".csv"
ARCHIVE = NAME + "-runs.json.gz"
GROUPS = ("mount", "overload", "reverse")


def verify_work(m):
    """Recover support, motion, load and energy gates independently of the integrator."""
    if m["status"] == "unseated":
        if m["admissible"] or m["credit"] != 0 or m["steps"] != 0 or m["failures"] != ["unseated"]:
            raise ValueError("Unseated drive accepted")
        return

    def equal(x, y):
        if not math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-10):
            raise ValueError(f"Inconsistent shaft motion or work: {x} vs {y}")

    elapsed = m["elapsed_ps"]
    equal(elapsed, m["steps"] * m["dt_ps"])
    equal(m["pitches"] * m["request"]["pitch_ps"], m["dt_ps"] * m["requested_steps"])
    complete = m["status"] == "completed"
    if complete and m["steps"] != m["requested_steps"]:
        raise ValueError("Wrong stage length")
    reference = m["target_driver_rad_ps"]
    ideal = -reference * m["ratio"]
    advance = m["driver_turns"] * m["ratio"]
    ratio = -m["follower_turns"] / advance if abs(2 * math.pi * advance) > 1e-9 else None
    if ratio is None:
        if m["ratio_fraction"] is not None:
            raise ValueError("Unexpected ratio")
    else:
        equal(ratio, m["ratio_fraction"])
    if m["steps"]:
        equal(m["throughput"], m["follower_turns"] * 2 * math.pi / (elapsed * ideal))
        rem = elapsed - (m["steps"] // 2) * m["dt_ps"]
        equal(
            m["late_throughput"],
            (m["follower_turns"] - m["halfway_follower_turns"]) * 2 * math.pi / (rem * ideal),
        )
    for which, initial in (("driver", reference), ("follower", ideal)):
        energy = (
            0.5
            * m[which + "_inertia_ev_ps2"]
            * (m["final_" + which + "_rad_ps"] ** 2 - (0.0 if m["cold"] else initial**2))
        )
        equal(m["delta_" + which + "_ev"], energy)
    equal(
        m["delta_translation_ev"], 0.5 * m["mass_ev_ps2_a2"] * m["final_velocity_angstrom_ps"] ** 2
    )
    equal(m["delta_spring_ev"], 0.5 * m["spring_ev_a2"] * m["final_travel_angstrom"] ** 2)
    de = math.fsum(
        m["delta_" + k + "_ev"] for k in ("driver", "follower", "contact", "translation", "spring")
    )
    equal(m["delta_energy_ev"], de)
    cost, useful, heat, net = [
        m[k] for k in ("positive_work_ev", "load_work_ev", "mount_heat_ev", "net_work_ev")
    ]
    if min(cost, useful, heat) < 0 or net > cost + 1e-9:
        raise ValueError("Negative dissipation or motor accounting")
    if m.get("minimum_gain") == m.get("maximum_gain") and m["steps"]:
        equal(
            net,
            m["bias_torque_pn_nm"]
            / fb.motor.EV_TO_PN_NM
            * (m["minimum_gain"] / m["gain"])
            * 2
            * math.pi
            * m["driver_turns"],
        )
    residual = net - useful - heat - m["delta_energy_ev"]
    error = abs(residual) / max(1e-8, cost, useful + heat, abs(m["delta_energy_ev"]))
    equal(residual, m["energy_error_ev"])
    equal(error, m["energy_error_fraction"])
    spent = cost + max(0.0, -de)
    delivery = useful / spent if complete and spent > 1e-10 else None
    if delivery is not None:
        equal(delivery, m["delivery_fraction"])
    elif m["delivery_fraction"] is not None:
        raise ValueError("Wrong delivery")
    equal(m["work_vs_ideal"], useful / m["ideal_work_ev"])
    equal(m["peak_reaction_nn"], max(m["peak_driver_nn"], m["peak_follower_nn"]))
    tests = dict(
        completed=complete,
        ratio=ratio is not None and abs(ratio - 1) <= 0.05,
        throughput=m["throughput"] is not None and 0.8 <= m["throughput"] <= 1.2,
        settled=m["late_throughput"] is not None and 0.9 <= m["late_throughput"] <= 1.1,
        support=m["peak_reaction_nn"] <= 8,
        clearance=m["min_r_over_sigma"] >= 0.68,
        phase=m["peak_phase_teeth"] <= 0.30,
        energy=delivery is not None and 0 <= delivery <= 1 + 2 * error + 1e-8 and error <= 0.005,
    )
    if [k for k, v in tests.items() if not v] != m["failures"] or all(tests.values()) != m[
        "admissible"
    ]:
        raise ValueError("Incorrect mechanical grade")
    equal(m["credit"], min(m["work_vs_ideal"], 1.0) if all(tests.values()) else 0.0)


def drive_stats(rows):
    m = [r["run"] for r in rows]
    active = [r for r in m if r["steps"]]
    n = sum(r["steps"] for r in active)
    return dict(
        **summary.summary(m),
        passed_ids=[r["index"] for r in rows if r["run"]["admissible"]],
        average_gain=summary.avg(r["mean_gain"] for r in active),
        peak_torque=max((r["peak_motor_pn_nm"] for r in active), default=None),
        fraction_capped=sum(r["capped_steps"] for r in active) / n if n else None,
        fraction_zero=sum(r["zero_steps"] for r in active) / n if n else None,
    )


def compare(cfg, phase, rows):
    if phase not in ("test", "duration"):
        raise ValueError("Only final trials")
    test = phase == "test"
    plan = cfg[phase]
    out = {}
    split = {}
    for dt in plan["dt_ps"]:
        observed = [r for r in rows if r["trial"]["dt"] == dt]
        methods = {a: [r for r in observed if r["arm"] == a] for a in plan["arms"]}
        if [m["index"] for m in methods["active"]] != (
            list(range(33)) if test else plan["indices"]
        ):
            raise ValueError("Missing installation")
        if any(
            [q["trial"] | {"design": None} for q in a]
            != [q["trial"] | {"design": None} for q in methods["active"]]
            for a in methods.values()
        ):
            raise ValueError("Different disturbances")
        by_arm = {}
        comparison = {}
        arms = {}
        for a, v in methods.items():
            sample = v[1:] if test else v
            by_arm[a] = dict(**drive_stats(sample), nominal=drive_stats([v[0]]))
            if test:
                by_arm[a]["conditions"] = {
                    s: drive_stats([r for r in sample if r["condition"] == s]) for s in GROUPS
                }
            arms[a] = [r["run"] for r in sample]
        for a in plan["arms"]:
            if a == "active":
                continue
            m = summary.paired(arms["active"], arms[a])
            if test:
                groups = [r["condition"] for r in methods["active"][1:]]
                m["interval"] = summary.bootstrap(
                    dict(evaluation=plan), arms["active"], arms[a], groups
                )
            comparison["active_minus_" + a] = m
        out[str(dt)] = dict(arms=by_arm, contrasts=comparison)
        split[dt] = arms
    refined, base = map(split.get, (0.0025, 0.005))
    return dict(
        steps=out, refined_minus_primary={k: summary.paired(refined[k], base[k]) for k in base}
    )


def process(root, parent, through):
    cfg = fb.settings()
    plan = fb.base.read(parent / prior.REPORT)
    if plan["protocol"] != digest(fb.base.PLAN):
        raise ValueError("Different planned layout study")
    selection = plan["selection"]
    layout = tuple(selection["choices"]["scheduled"][0])
    pin = selection["sha256"]
    result = dict(layout=list(layout), prior=pin, protocol=digest(fb.PLAN), stages={})
    records = []
    engines = set()
    for phase in fb.PHASES[: fb.PHASES.index(through) + 1]:
        path = root / (phase + ".json")
        if phase in ("shortlist", "selection"):
            computed = fb.decision(cfg, root, phase, layout, pin)
            locked = fb.base.read(path)
            if not prior.same(computed, locked):
                raise ValueError("Different controller selection")
            result[phase] = dict(sha256=digest(path), **locked)
            continue
        trial = fb.verified(cfg, root, phase, layout, pin)
        meta = trial["plan"]
        engines.add((meta["binary"], fb.fingerprint(meta["sources"])))
        if len(engines) > 1 or meta["sources"] != plan["stages"]["development"]["plan"]["sources"]:
            raise ValueError("Changed mechanical build")
        rows = trial["rows"]
        stage = dict(
            sha256=digest(path),
            identity=trial["id"],
            outcomes=trial["sha256"],
            n=len(rows),
            passed=sum(r["run"]["admissible"] for r in rows),
            steps=sum(r["run"]["steps"] for r in rows),
            status=dict(Counter(r["run"]["status"] for r in rows)),
        )
        result["stages"][phase] = stage
        if phase in ("test", "duration"):
            result[phase] = compare(cfg, phase, rows)
        if phase == "profile":
            result["recordings"] = [
                dict(
                    index=r["index"],
                    load=r["run"]["request"]["loads"][0],
                    n=len(r["commands"]),
                    filled=len(r["commands"]) - r["run"].get("readings", 0),
                    sha256=fb.motor.signature(r["commands"]),
                )
                for r in rows
            ]
        for row in rows:
            verify_work(row["run"])
            fields = summary.original.flat(phase, row)
            fields["host"] = "Linux"
            settings = fields.pop("controller")
            records.append(
                dict(
                    index=row["index"],
                    arm=row["arm"],
                    **settings,
                    delivery_with_failures=fb.base.drive.value(row["run"]),
                    row_sha256=fb.fingerprint(row),
                    **fields,
                )
            )
    result["trials"] = len(records)
    result["steps"] = sum(r["steps"] for r in records)
    result["code"] = fb.sources()
    return result, records


def flat(rows):
    s = io.StringIO()
    table = csv.DictWriter(s, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    return s.getvalue().encode()


def save(root, parent, through, folder):
    value, rows = process(root, parent, through)
    folder.mkdir(exist_ok=True, parents=True)
    csv_path = folder / READINGS
    csv_path.write_bytes(flat(rows))
    target = folder / ARCHIVE
    names = fb.PHASES[: fb.PHASES.index(through) + 1]
    data = {name: fb.base.read(root / (name + ".json")) for name in names}
    with (
        target.open("wb") as stream,
        gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=6) as f,
    ):
        f.write(
            json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        )
    atomic_json(
        folder / REPORT,
        dict(**value, csv=digest(csv_path), archive=digest(target), through=through),
    )
    return replay(folder, parent)


def read(folder):
    info = fb.base.read(folder / REPORT)
    if info["archive"] != digest(folder / ARCHIVE) or info["csv"] != digest(folder / READINGS):
        raise ValueError("Wrong feedback report inputs")
    with gzip.open(folder / ARCHIVE, "rt", encoding="utf-8") as stream:
        phases = json.load(stream)
    if tuple(phases) != fb.PHASES[: fb.PHASES.index(info["through"]) + 1]:
        raise ValueError("Missing or extra stage")
    return info, phases


def replay(folder, parent=None):
    info, data = read(folder)
    with TemporaryDirectory(prefix="drive-feedback-") as d:
        root = Path(d)
        for k, x in data.items():
            atomic_json(root / (k + ".json"), x)
        recovered, rows = process(root, parent or folder, info["through"])
    if (
        not prior.same(recovered, {k: info[k] for k in recovered})
        or flat(rows) != (folder / READINGS).read_bytes()
    ):
        raise ValueError("Changed motion table or summary")
    return info


def controls(load, folder=Path("reports")):
    """Recover the externally replayed torque command for one signed load, in sample order."""
    meta, items = read(folder)
    (trial,) = [r for r in items["profile"]["rows"] if r["run"]["request"]["loads"] == [load]]
    values = tuple(trial["commands"])
    (receipt,) = [r for r in meta["recordings"] if r["load"] == load]
    if len(values) != receipt["n"] or fb.motor.signature(values) != receipt["sha256"]:
        raise ValueError("Unknown replay profile")
    return fb.motor.Governor(*trial["control"]), values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=fb.RUNS)
    p.add_argument("--parent", type=Path, default=Path("reports"))
    p.add_argument("--through", choices=fb.PHASES, default="duration")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.root.resolve()):
        p.error("Keep reports outside of the experiment folder")
    value = replay(a.out, a.parent) if a.verify else save(a.root, a.parent, a.through, a.out)
    print(value["through"], value["trials"], value["steps"], digest(a.out / REPORT))
    if "test" in value:
        print(value["test"]["steps"]["0.005"]["contrasts"]["active_minus_scheduled"])
