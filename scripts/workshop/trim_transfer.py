"""One physical test per unique transfer nominated on the two light trims."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import trim_transfer as score
from atompile.fetch import digest
from nanollm.workshop import trim_policies as policy

if __package__:
    from . import trim_loads as original
else:
    import trim_loads as original

plan, static, encode = original.plan, original.static, original.encode
t = policy.t
task = score.task
op, p, rig = static.op, static.p, static.rig
PLAN = original.PLAN
LEVEL = "middle"
ROOT = Path("runs/trim-exchange")
OUT = Path("reports/trim-exchange.json")
RAW = Path("reports/trim-exchange.json.gz")


def geometry(originals, inventory, choices):
    parents = originals.record
    roster = score.resolve(choices)
    driver, body = t.f.stock()
    refs = t.read(t.CALIBRATION)["calibration"]
    drawings, profiles, meshes = {}, {}, {}
    for tag, (parent, i, uid) in roster.items():
        src = parents["drawings"][parent]
        case = inventory["cases"][parent]
        child = case["children"][i]
        ids = task.game.edit(case["row"], i, src["removed"])
        cut = body.build(ids)
        gear = cut.part
        mesh = plan.f.parts.Mesh(driver, gear)
        desc = plan.f.describe(plan.f.Rig(tag, mesh))
        if (
            child["carbon_sha256"] != uid
            or task.earlier.stamp(ids) != uid
            or list(t.cp.p.composition(gear)) != case["composition"]
            or any(
                desc[k] != src[k]
                for k in (
                    "driver",
                    "driver_atoms",
                    "follower_atoms",
                    "mass_mDa",
                    "diameters_A",
                    "envelope_A",
                )
            )
            or plan.service.exterior(gear).tobytes()
            != plan.service.exterior(originals.meshes[parent].follower).tobytes()
        ):
            raise ValueError("Changed carbon exchange or exterior")
        # An unresolved spring solve still gets every physical test.
        if child["k_A2"] is not None:
            fit = plan.springs(child, refs)
            fresh = op.spring(gear)["stiffness_A2"]
            if any(abs(fresh[k] - v) > 1e-7 for k, v in fit["stiffness_A2"].items()):
                raise ValueError("Changed elastic estimate")
        else:
            first = parents["profiles"][parent]
            fit = {k: first[k] for k in ("stiffness_A2", "estimates")}
        drawings[tag] = dict(
            **desc,
            removed=ids,
            caps=len(cut.caps),
            carbon_sha256=uid,
            center_change_A=cut.checks["center_change_angstrom"],
            parent=parent,
            move=i,
        )
        profiles[tag] = dict(
            mass_mDa=src["mass_mDa"],
            follower_atoms=src["follower_atoms"],
            fallback=child["k_A2"] is None,
            **fit,
        )
        meshes[tag] = mesh
    fields = op.fixtures({k: v.follower for k, v in meshes.items()})
    if encode(fields) != encode(parents["fields"]) or len(
        {d["follower"] for d in drawings.values()}
    ) != len(drawings):
        raise ValueError("Different fixture or repeated physical child")
    return plan.service.Inputs(
        originals.settings,
        meshes,
        dict(
            choices=choices,
            drawings=drawings,
            profiles=profiles,
            fields=fields,
            limits=parents["limits"],
        ),
    )


def prepare(pin):
    inventory, votes = policy.locked(pin)
    controls = plan.locked(PLAN)
    return geometry(controls, inventory, votes["choices"])


def collect(root, info, picks):
    if root.is_symlink() or {x.name for x in root.iterdir()} != {LEVEL}:
        raise ValueError("Expected only the middle level")
    top = root / LEVEL
    if top.is_symlink() or {x.name for x in top.iterdir()} != {"plan.sha256", "first", "second"}:
        raise ValueError("Missing one traversal")
    mark = top / "plan.sha256"
    if mark.is_symlink() or not mark.is_file():
        raise ValueError("Missing plan digest")
    op.write_once(mark, picks.encode(), True)
    rows = {}
    for part in (top / "first", top / "second"):
        if part.is_symlink() or {x.name for x in part.iterdir()} != set(info["profiles"]):
            raise ValueError("Need every selected body")
        for key in info["profiles"]:
            count = info["profiles"][key]["follower_atoms"]
            row = static.read(part / key, picks, key, LEVEL, task.TORQUE, count)
            if encode(row) != encode(rows.setdefault(key, row)):
                raise ValueError("Different repeat")
    return rows


def evaluate(info, rows, pin, parents):
    if set(rows) != set(info["profiles"]) or set(rows) != set(score.resolve(info["choices"])):
        raise ValueError("Need exactly the nominated gears")
    results = {}
    for k, row in rows.items():
        if row["plan"] != pin or row["name"] != k or row["level"] != LEVEL:
            raise ValueError("Different assignment")
        profile = info["profiles"][k]
        grade = static.a.evaluate(row, task.TORQUE, profile, info["fields"], info["limits"])
        results[k] = dict(**grade, mass_mDa=profile["mass_mDa"], fallback=profile["fallback"])
    return results, score.grade(info["choices"], parents, results)


def pack(mode, root, reserve, info, pin, parent_report):
    if mode not in ("record", "verify", "check"):
        raise ValueError("Unknown transfer operation")
    if original.OUT.is_symlink() or digest(original.OUT) != parent_report:
        raise ValueError("Different parent measurements")
    parent = original.pack("check", None, None)
    record = mode == "record"
    if any(x.is_symlink() or record and x.exists() for x in (OUT, RAW)):
        raise ValueError("Use fresh outputs")
    if record:
        rig.f.budget(OUT.parent, reserve, 2 * op.LIMIT)
    collected = collect(root, info, pin) if mode != "check" else None
    rows = op.archive(RAW, collected, record)
    results, decision = evaluate(info, rows, pin, parent["results"])
    out = dict(
        version="trim-transfer-1",
        rules=task.RULES,
        plan=PLAN,
        picks=pin,
        driver=digest(Path(__file__)),
        grading=digest(Path(score.__file__)),
        parent_report=parent_report,
        raw=digest(RAW),
        nominal_pN_nm=task.TORQUE,
        drawings=info["drawings"],
        results=results,
        decision=decision,
    )
    op.write_once(OUT, encode(out), not record)
    print(digest(OUT), decision["distinct"], decision["passed"], decision["repaired"])
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("measure", "repeat", "record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    cli.add_argument("--picks", required=True)
    cli.add_argument("--parent-report")
    args = cli.parse_args()
    inputs = prepare(args.picks)
    if args.mode in ("measure", "repeat"):
        args.plan = args.picks
        args.level = LEVEL
        original.sweep(args, inputs)
        return
    if not args.parent_report:
        cli.error("Specify the independently measured --parent-report")
    pack(
        args.mode, args.root, args.output_reserve_gb, inputs.record, args.picks, args.parent_report
    )


if __name__ == "__main__":
    main()
