"""Assemble one practice edition with consistent body, proposal and sample IDs."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import compliance, gear_states, integrity
from atompile import five_loads as scoring
from atompile import gear_bodies as api
from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import carve, tandem, turn_live
from nanollm.rival import package

from . import body_cuts as c
from . import body_topology as thin
from . import five_loads as runs
from . import tooth_rows as rows
from . import two_archive as two

NAME = "gear-bodies"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/gear-bodies.md")
RECEIPT = Path("reports/gear-bodies-dataset.json")
PROOF = Path("reports/gear-bodies-audit.json")
PLAN = "e0e188b217c456f534359af284c4f7939e6f73307d3a6f669fb3ba3eb56ade42"
EARLIER = "b9e09cdcd47b5ceb42ce84f4f6296b08015164b6d101bbf028f493f4ae93107b"
RULES = "f3bada4bb45c212db8c0b080c9957dbd6714a28a08aa1c57e2f5c7f9af3d11b1"
PROGRAMS = Path("reports/body-programs.json.gz")
PATHS = Path("reports/body-paths.json.gz")
RAW = Path("reports/five-loads.json.gz")
LIGHT = Path("configs/compliance.json")
CYCLES = Path("reports/compliance.json")
AUDIT = Path("reports/compliance-audit.json")
RESULTS = Path("reports/five-loads.json")
STATIC = ("body-twist", "body-settled", "body-endpoints", "body-paths-twist")
FILES = ("body-search", "body-screen", "body-topology", "body-drives", "body-routes", *STATIC)
ARMS = ("grid", "graph-varied", "graph-regular", "spring-varied", "spring-regular")
TEXT, INT, LONG, FLOAT, BOOL = pa.string(), pa.int16(), pa.int32(), pa.float64(), pa.bool_()
SITES = pa.list_(LONG)
VECTOR = pa.list_(pa.list_(FLOAT, 3))
PROXY = pa.struct(
    dict(score_A2=FLOAT, direct=LONG, second=LONG, free_carbons=LONG, first_share=FLOAT)
)
ROTORS = pa.schema(
    [
        *two.ROTORS,
        *(
            pa.field(k, t)
            for k, t in dict(
                id=TEXT,
                parent=TEXT,
                tooth_mask=INT,
                retained=SITES,
                removed=SITES,
                caps=two.PAIR,
                body_carbons=SITES,
                carbon_sha256=TEXT,
                cap_length_angstrom=FLOAT,
                mass_mDa=LONG,
                moment_Da_A2=FLOAT,
            ).items()
        ),
    ]
)
PROPOSALS = pa.schema(
    dict(
        id=TEXT,
        branch=TEXT,
        seed=LONG,
        proposal=INT,
        parent=TEXT,
        result=TEXT,
        pair_mDa=LONG,
        carbon_sha256=TEXT,
        body_carbons=SITES,
        slots=pa.list_(pa.list_(LONG, 5)),
        conductance=FLOAT,
        width=FLOAT,
        axial=FLOAT,
        target=INT,
        requested=SITES,
        new=SITES,
        proxy=PROXY,
        selected_body=TEXT,
        record_json=TEXT,
    )
)
PAIRS = pa.schema(
    dict(
        body=TEXT,
        driver=TEXT,
        follower=TEXT,
        proposal=TEXT,
        mass_mDa=LONG,
        envelope_A=pa.list_(FLOAT, 3),
        diameters_A=pa.list_(FLOAT, 2),
        budgets=pa.list_(INT),
        driver_atoms=LONG,
        follower_atoms=LONG,
        moment_Da_A2=FLOAT,
        twist_status=TEXT,
        retained=FLOAT,
        compliance_status=TEXT,
    )
)
CONTACTS = pa.struct(
    dict(
        lost_bonds=LONG,
        extra_cc=LONG,
        extra_ch=LONG,
        extra_hh=LONG,
        inner=LONG,
        longest_bond_A=FLOAT,
    )
)
TWIST = pa.schema(
    dict(
        body=TEXT,
        angle_deg=FLOAT,
        first_valid=BOOL,
        valid=BOOL,
        error=TEXT,
        first_energy_eV=FLOAT,
        first_mobile_norm_eV_A=FLOAT,
        energy_eV=FLOAT,
        mobile_norm_eV_A=FLOAT,
        holding_pN_nm=FLOAT,
        holding_eV_per_rad=FLOAT,
        hub_eV_per_rad=FLOAT,
        contacts=CONTACTS,
        record_json=TEXT,
    )
)
CYCLE = pa.schema(
    dict(
        body=TEXT,
        index=INT,
        load_pN_nm=FLOAT,
        angle_mdeg=FLOAT,
        energy_eV=FLOAT,
        holding_pN_nm=FLOAT,
        hub_pN_nm=FLOAT,
        max_departure_A=FLOAT,
        max_increment_A=FLOAT,
        mobile_norm_eV_A=FLOAT,
        net_torque_eV_rad=FLOAT,
        net_force_eV_A=FLOAT,
        repeat_force_eV_A=FLOAT,
        repeat_energy_eV=FLOAT,
        contacts=CONTACTS,
        state_sha256=TEXT,
        solver_json=TEXT,
    )
)
STATES = pa.schema(
    dict(body=TEXT, index=INT, state_sha256=TEXT, positions_angstrom=VECTOR, forces_eV_A=VECTOR)
)
DYNAMIC = pa.schema(
    [
        *two.MEASUREMENTS,
        *(
            pa.field(k, t)
            for k, t in dict(
                panel=TEXT,
                body=TEXT,
                load_index=INT,
                start=TEXT,
                reused=BOOL,
                supply_eV=FLOAT,
                within_budget_pass=BOOL,
                blocked=BOOL,
                mean_torque_pN_nm=FLOAT,
                power_nW=FLOAT,
                uniform_eV=FLOAT,
                variable_eV=FLOAT,
                variable_share=FLOAT,
                rms_deviation_rad_ps=FLOAT,
                mean_speed_rad_ps=FLOAT,
                result_json=TEXT,
            ).items()
        ),
    ]
)
TASKS = pa.schema(dict(id=TEXT, rules=TEXT, plan=TEXT, results=TEXT))
COUNTS = {
    "rotors": {"geometry": 13},
    **{
        k: {"practice": n}
        for k, n in dict(
            pairs=12, proposals=5632, twists=55, cycles=99, states=99, measurements=7680, tasks=2
        ).items()
    },
}


def read(path):
    return json.loads(path.read_bytes())


def encoded(x):
    return c.encode(x).decode()


def compressed(path, limit):
    if path.is_symlink() or path.stat().st_size > limit:
        raise ValueError("Unexpected compressed source")
    with gzip.open(path, "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Oversized source")
    return json.loads(raw)


def reports():
    a, b, t = (read(Path("reports") / name) for name in runs.settings()["shapes"])
    if digest(runs.DRAWINGS) != PLAN or digest(LIGHT) != RULES:
        raise ValueError("Changed tasks")
    return a, b, t


def selected():
    a, b, t = reports()
    choices = {}
    for name, record in (
        ("ring", a["ring"]),
        ("selected", a["selected"]),
        ("spring-ring", b["ring"]),
        ("spring-varied", b["selected"]),
    ):
        choices[name] = f"opening.{record['id']:04d}", record["carbon_sha256"]
    for arm in thin.ARMS:
        for seed in thin.SEEDS:
            q = t["searches"][arm][str(seed)]["choice"]
            choices[f"{arm}-{seed}"] = (f"{arm}.{seed}.{q['path'][-1]:04d}", q["carbon_sha256"])
    if list(choices) != list(api.BODIES[2:]) or len({q[1] for q in choices.values()}) != 10:
        raise ValueError("Missing or repeated selection")
    return choices


def proposals():
    a, b, t = reports()
    opening = compressed(PROGRAMS, 8_000_000)
    history = compressed(PATHS, 16_000_000)
    for prior, raw in ((b, opening), (t, history)):
        if prior["history_sha256"] != hashlib.sha256(c.encode(raw)).hexdigest():
            raise ValueError("Different proposal history")
    _, body = c.stock()
    choices = {uid: (name, pin) for name, (uid, pin) in selected().items()}
    output = []

    def add(uid, parent, item, branch, seed, ids):
        stamp = item.get("carbon_sha256")
        if stamp != (None if ids is None else c.stamp(ids)):
            raise ValueError("Wrong carbon IDs")
        name = None
        if uid in choices:
            name, pin = choices.pop(uid)
            if pin != stamp or item["result"] != "eligible":
                raise ValueError("Unmatched finalist")
        out = {
            **item,
            "id": uid,
            "parent": parent,
            "branch": branch,
            "seed": seed,
            "proposal": item["id"],
            "body_carbons": ids,
            "selected_body": name,
            "record_json": encoded(item),
        }
        output.append(out)

    for row in opening:
        i = row["id"]
        if i != len(output):
            raise ValueError("Wrong opening index")
        parent = None if row["parent"] is None else f"opening.{row['parent']:04d}"
        try:
            ids = body.project([c.Slot(*q) for q in row["slots"]]).tolist()
        except c.Rejected as err:
            if str(err) != row["result"]:
                raise ValueError("Different projection failure") from err
            ids = None
        add(f"opening.{i:04d}", parent, row, ARMS[i // 512], None if i < 512 else c.SEED, ids)
    for arm in thin.ARMS:
        for seed in thin.SEEDS:
            prior = {-1: set()}
            for row in history[arm][str(seed)]:
                j = row["parent"]
                parent = None if j == -1 else f"{arm}.{seed}.{j:04d}"
                ids = None
                if "new" in row:
                    if prior[j].intersection(row["new"]):
                        raise ValueError("Repeated carbon")
                    ids = sorted(prior[j].union(row["new"]))
                    if row["result"] == "intermediate":
                        prior[row["id"]] = set(ids)
                add(f"{arm}.{seed}.{row['id']:04d}", parent, row, arm, seed, ids)
    if choices or len(output) != len({r["id"] for r in output}) or len(output) != 5632:
        raise ValueError("Incomplete selection or history")
    return pa.Table.from_pylist(output, schema=PROPOSALS)


def rotors():
    a, b, t = reports()
    _, body = c.stock()
    gear = {
        "S8": rows.variant("S8", 0),
        "intact": rows.variant("H16", 0),
        "reference": rows.variant("H16", 963),
    }
    deletions = {}
    for label, old, entry in (
        ("ring", a, "ring"),
        ("selected", a, "selected"),
        ("spring-ring", b, "ring"),
        ("spring-varied", b, "selected"),
    ):
        ids = body.project([c.Slot(*v) for v in old[entry]["slots"]])
        gear[label] = body.build(ids)
        deletions[label] = ids.tolist()
    for arm in thin.ARMS:
        for seed in thin.SEEDS:
            key = f"{arm}-{seed}"
            ids = t["searches"][arm][str(seed)]["choice"]["removed_carbon_ids"]
            gear[key] = body.build(np.asarray(ids, dtype=int))
            deletions[key] = ids
    out = []
    choices = selected()
    line = read(runs.DRAWINGS)["drawings"]
    for name, item in gear.items():
        side = "S8" if name == "S8" else "H16"
        root = name in ("S8", "intact")
        ids = deletions.get(name, [])
        stamp = c.stamp(ids) if ids else None
        if name in choices and stamp != choices[name][1]:
            raise ValueError("Changed cap origins")
        part = item.part
        measured = line[name]["follower"] if name != "S8" else line["intact"]["driver"]
        if runs.signature(part) != measured:
            raise ValueError("Changed drawing")
        out.append(
            dict(
                id=name,
                rotor=side,
                teeth=part.teeth,
                origin=part.origin,
                source=turn_live.CAD[side],
                atomic_numbers=part.atoms.numbers.tolist(),
                positions_angstrom=part.atoms.xyz.tolist(),
                bond_index=part.bonds.tolist(),
                tooth_mask=0 if root else 963,
                parent=None if root else ("intact" if name == "reference" else "reference"),
                body_carbons=ids,
                carbon_sha256=stamp,
                retained=item.retained.tolist(),
                removed=item.removed.tolist(),
                caps=item.caps.tolist(),
                cap_length_angstrom=carve.LENGTH,
                mass_mDa=c.mass(part.atoms),
                moment_Da_A2=part.inertia,
            )
        )
    return pa.Table.from_pylist(out, schema=ROTORS)


def twist():
    x, y, z, t = [read(Path("reports") / (key + ".json")) for key in STATIC]
    _, _, choices = reports()
    results = {}
    for name in ("reference", "ring", "selected"):
        results[name] = [
            dict(angle_deg=u["angle_deg"], initial=u, refined=v)
            for u, v in zip(x["results"][name]["points"], y["results"][name]["points"], strict=True)
        ]
    for name, source in (("spring-ring", "ring"), ("spring-varied", "selected")):
        results[name] = z["results"][source]["trials"]
    for arm in thin.ARMS:
        for seed in thin.SEEDS:
            sha = choices["searches"][arm][str(seed)]["choice"]["carbon_sha256"]
            results[f"{arm}-{seed}"] = t["measurements"][sha]["trials"]
    if tuple(results) != api.BODIES[1:]:
        raise ValueError("Wrong twist lineup")
    out = []
    for name, records in results.items():
        if [r["angle_deg"] for r in records] != [0, -0.1, 0.1, -0.2, 0.2]:
            raise ValueError("Wrong twist grid")
        for record in records:
            first = record.get("initial", {})
            final = record.get("refined", {})
            out.append(
                dict(
                    body=name,
                    angle_deg=record["angle_deg"],
                    error=record.get("error"),
                    first_valid=first.get("valid"),
                    first_energy_eV=first.get("energy_eV"),
                    first_mobile_norm_eV_A=first.get("mobile_norm_eV_A"),
                    contacts=final.get("final_contacts"),
                    record_json=encoded(record),
                    **{
                        k: final.get(k)
                        for k in (
                            "valid",
                            "energy_eV",
                            "mobile_norm_eV_A",
                            "holding_pN_nm",
                            "holding_eV_per_rad",
                            "hub_eV_per_rad",
                        )
                    },
                )
            )
    return pa.Table.from_pylist(out, schema=TWIST)


def proposal_check(table, drawings, full=True):
    """One graph per unique constructed shape. Check selection against every winner."""
    index = {}
    seen = {}
    count = 0
    for part in table.to_batches(max_chunksize=128):
        for row in part.to_pylist():
            uid = row["id"]
            if uid in index or (row["parent"] is not None and row["parent"] not in index):
                raise ValueError("Unresolved parent")
            index[uid] = row["result"]
            if row["result"] not in ("eligible", "intermediate", "over mass"):
                continue
            count += 1
            k = row["carbon_sha256"]
            if k != c.stamp(row["body_carbons"]):
                raise ValueError("Different edit history")
            if k in seen and seen[k] != row["pair_mDa"]:
                raise ValueError("Inconsistent mass for the same drawing")
            if (full and k not in seen) or row["selected_body"]:
                finished = drawings.proposal(row)
                if row["selected_body"]:
                    api.consistent(drawings.original[row["selected_body"]], finished)
            seen[k] = row["pair_mDa"]
    return dict(
        outcomes=dict(sorted(Counter(index.values()).items())),
        constructed=count,
        distinct=len(seen),
    )


def load_table(plan, raw):
    cfg = runs.settings()
    output = []
    mount = tandem.Mount(cfg["span_A"], cfg["axial_A"], cfg["register"])
    identities = set()
    modes = {}
    for r in raw:
        panel, name, i, tooth, drive, start = r["key"]
        if (i, tooth) not in modes:
            modes[i, tooth] = {(d, s): q for d, s, q in runs.cases(i, tooth)}
        case = modes[i, tooth][drive, start]
        idx = api.BODIES.index(name)
        label = f"{name}.{panel}.{i}.{tooth}"
        if (label, drive, start) in identities:
            raise ValueError("Duplicate physical launch")
        identities.add((label, drive, start))
        result = r["result"]
        original = two.measurement(
            label, idx, drive, api.STARTS.index(start), mount, case, runs.mode(panel), result
        )
        credit = scoring.measure(r, cfg, plan["drawings"][name]["moment_Da_A2"])
        passed = credit.pop("passed")
        ok = credit.pop("ok")
        if passed is not result["admissible"]:
            raise ValueError("Wrong measurement")
        output.append(
            dict(
                **original,
                panel=panel,
                body=name,
                load_index=i,
                start=start,
                reused=runs.prior(r["key"][:4]),
                within_budget_pass=ok,
                **credit,
                result_json=encoded(result),
            )
        )
    return pa.Table.from_pylist(output, schema=DYNAMIC)


def cycle_table(data):
    return pa.Table.from_pylist(
        [
            dict(body=name, **r, solver_json=encoded(r["solver"]))
            for name, records in data["readings"].items()
            for r in records
        ],
        schema=CYCLE,
    )


def local_states(folder, cycles, plan):
    if folder.is_symlink():
        raise ValueError("Unexpected state link")
    for name, items in cycles["readings"].items():
        n = plan["drawings"][name]["follower_atoms"]
        for i, r in enumerate(items):
            path = folder / f"{name}.{i}.bin"
            if path.is_symlink() or path.stat().st_size != 48 * n or r["index"] != i:
                raise ValueError("Unexpected state")
            a = gear_states.array(n, path.read_bytes(), r["state_sha256"])
            yield dict(
                body=name,
                index=i,
                positions_angstrom=a[:, :3].tolist(),
                forces_eV_A=a[:, 3:].tolist(),
                state_sha256=r["state_sha256"],
            )


def verify_states(drawings, cycles, states):
    """Recompute signed angles and net forces and check continuity across load changes."""
    cursor = iter(states)
    count = 0
    for name, records in cycles["readings"].items():
        base = None
        previous = None
        last = None
        for r in records:
            row = next(cursor, None)
            if row is None:
                raise ValueError("Missing static point")
            rotor = drawings.original[name]
            a = gear_states.recover(rotor, dict(body=name, **r), row)
            gear_states.compare(rotor, r, a, base, previous)
            if last is not None:
                load = r["load_pN_nm"] / gear_states.EV_TO_PN_NM
                start = last["energy_eV"] - load * math.radians(last["angle_mdeg"] / 1000)
                stop = r["energy_eV"] - load * math.radians(r["angle_mdeg"] / 1000)
                if (
                    max(
                        abs(start - r["solver"]["initial_potential_eV"]),
                        abs(start - stop - r["solver"]["drop_eV"]),
                    )
                    > 5e-6
                ):
                    raise ValueError("Discontinuous load path")
            last = r
            previous = a[:, :3]
            if base is None:
                base = previous
            count += len(a)
    if next(cursor, None) is not None:
        raise ValueError("Extra static point")
    return count


def pair_table(plan, rated, cycles):
    choices = selected()
    line = plan["drawings"]
    out = []
    for name in api.BODIES:
        z = rated["static"][name]
        status = cycles["judgments"].get(name, {}).get("status", "unmeasured")
        out.append(
            dict(
                line[name],
                body=name,
                driver="S8",
                follower=name,
                proposal=choices.get(name, (None,))[0],
                twist_status=z["status"],
                retained=z.get("retained"),
                compliance_status=status,
            )
        )
    return pa.Table.from_pylist(out, schema=PAIRS)


def task_table(plan, rated, cycles):
    return pa.Table.from_pylist(
        [
            dict(
                id="five-loads",
                rules=encoded(runs.settings()),
                plan=encoded(plan),
                results=encoded(rated),
            ),
            dict(
                id="compliance",
                rules=encoded(read(LIGHT)),
                plan=encoded(plan),
                results=encoded({k: cycles[k] for k in ("judgments", "limits")}),
            ),
        ],
        schema=TASKS,
    )


def observations():
    plan = read(runs.DRAWINGS)
    if runs.plan() != plan or digest(runs.REUSED) != EARLIER:
        raise ValueError("Different starting graphs or re-used launches")
    rated = read(RESULTS)
    raw = compressed(RAW, 30_000_000)
    if rated["raw_sha256"] != hashlib.sha256(c.encode(raw)).hexdigest() or (
        raw["previous_sha256"] != EARLIER
        or raw["plan_sha256"] != PLAN
        or rated["plan"] != PLAN
        or rated["previous"] != EARLIER
    ):
        raise ValueError("Different load data")
    records = raw["measurements"]
    if scoring.report(runs.settings(), plan, records) != rated["services"]:
        raise ValueError("Different launch scoring")
    data = read(CYCLES)
    if (
        data["config_sha256"] != RULES
        or data["plan"] != PLAN
        or read(AUDIT)["observations"] != digest(CYCLES)
    ):
        raise ValueError("Changed static evidence")
    return plan, rated, data, records


def tables(plan, rated, data, records):
    yield "rotors", "geometry", rotors()
    yield "proposals", "practice", proposals()
    yield "pairs", "practice", pair_table(plan, rated, data)
    yield "twists", "practice", twist()
    yield "cycles", "practice", cycle_table(data)
    yield "measurements", "practice", load_table(plan, records)
    yield "tasks", "practice", task_table(plan, rated, data)


def sources():
    return {
        "five-loads-rules.json": runs.CONFIG,
        "compliance-rules.json": LIGHT,
        **{p.name: p for p in [runs.DRAWINGS, CYCLES, AUDIT, RESULTS]},
        **{name + ".json": Path("reports") / (name + ".json") for name in FILES},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def details():
    return dict(
        protocol=PLAN,
        counts=COUNTS,
        package=digest(Path(__file__)),
        reused=384,
        sources={k: digest(v) for k, v in sources().items()},
        raw={p.name: digest(p) for p in (RAW, PATHS, PROGRAMS)},
        scripts={
            m.__name__: digest(Path(m.__file__))
            for m in (
                gear_states,
                api,
                api.geo,
                compliance,
                scoring,
                scoring.brake,
                c,
                thin,
                runs,
                rows,
                two,
                package,
                carve,
                turn_live,
                tandem,
            )
        },
    )


def prepare(path, folder):
    pkg = Package(path, link_large=True)
    for name, q in sources().items():
        pkg.add(q, "provenance/" + name)
    plan, rated, cycles, records = observations()
    for name, split, table in tables(plan, rated, cycles, records):
        package.store(pkg, name, split, split, table)
        print(name, split, len(table), flush=True)
    # One shard per body so the coordinates and forces can be fetched independently.
    cursor = iter(local_states(folder, cycles, plan))
    for i, name in enumerate(api.BODIES[1:]):
        raw = [next(cursor) for _ in range(9)]
        if {r["body"] for r in raw} != {name}:
            raise ValueError("Changed state order")
        table = pa.Table.from_pylist(raw, schema=STATES)
        package.store(pkg, "states", "practice", f"{i:02d}", table)
    if next(cursor, None) is not None:
        raise ValueError("Extra state")
    pkg.finish(CARD, "AtomPile Gear Bodies", "pairs", {k: turn_live.CAD[k] for k in ("S8", "H16")})
    if dict(pkg.totals) != COUNTS:
        raise ValueError("Unexpected Gear Bodies counts")
    return dict(
        **integrity.verify(path, sha256=digest(path / "manifest.json")),
        **details(),
        card=digest(CARD),
    )


def launches_check(rows, drawings):
    seen = set()
    total = 0
    unseated = 0
    for row in rows:
        if row["status"] == "unseated":
            unseated += 1
            continue
        key = row["body"], row["panel"], row["drive"], row["load_index"], row["start"]
        if key not in seen:
            d = drawings.launch(row)
            if len(d["atomic_numbers"]) != sum(
                len(drawings.variants[k].part.atoms) for k in ("S8", row["body"])
            ):
                raise ValueError("Wrong launch shape")
            seen.add(key)
        if row["status"] == "completed":
            q = scoring.brake.measurement(
                row, moment_da_a2=drawings.original[row["body"]]["moment_Da_A2"]
            )
            for k, v in q.items():
                if v is None:
                    if row[k] is not None:
                        raise ValueError("Unexpected value")
                else:
                    gear_states.close(row[k], v)
        total += 1
    if total + unseated != COUNTS["measurements"]["practice"]:
        raise ValueError("Wrong number of launches")
    return dict(seated=total, unseated=unseated, poses_checked=len(seen))


def check(folder, sha, public=False):
    """Rebuild all derived tables. The state arrays come entirely from the archive."""
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != v for k, v in details()["sources"].items()):
            raise ValueError("Different sources")
    db = Snapshot(folder, sha256=sha)
    if db.counts != COUNTS:
        raise ValueError("Wrong table inventory")
    records = observations()
    drawings = api.Drawings.from_tables(db)
    for name, split, expected in tables(*records):
        saved = pa.Table.from_batches(list(db.batches(name, split)))
        if not saved.equals(expected):
            raise ValueError("Changed " + name)
        if name == "proposals":
            history = proposal_check(saved, drawings)
        if name == "measurements":
            launch = launches_check(api.rows(db, name, split), drawings)
        print("verified", name, split, len(expected), flush=True)
    api.loads(db)
    api.elastic(db)
    atoms = verify_states(drawings, records[2], api.rows(db, "states", "practice"))
    if atoms != read(AUDIT)["atom_records"]:
        raise ValueError("Different state inventory")
    return dict(
        dataset=sha, **details(), proposal_summary=history, launches=launch, atom_records=atoms
    )
