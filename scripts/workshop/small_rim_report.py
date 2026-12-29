"""Join the two independent Small Rim obligations without rerunning the solvers."""

from argparse import ArgumentParser
from pathlib import Path

from atompile import small_rim as result
from nanollm.workshop import small_rim_drive as drive

if __package__:
    from . import check_small_rim as audit
else:
    import check_small_rim as audit

d = drive.s
flow = audit.experiment


def controls():
    previous = d.read(d.EARLIER)
    light = d.read(d.RELAXED)
    out = {}
    for name in d.settings()["bodies"]:
        prior = previous if name in ("reference", "ring") else light
        out["963." + name] = prior["readings"][name]
    return out


def grade(plan, cycles, checked, pin):
    if d.digest(d.CYCLES) != cycles or d.digest(d.AUDIT) != checked or d.digest(d.TEST) != pin:
        raise ValueError("Verify both cycles and rigid launches first")
    setup = d.sealed(plan)
    fixture, _ = flow.rig.inputs()
    note = d.read(d.CYCLES)
    if (
        note["plan"] != plan
        or note["solver"] != flow.rig.header(flow.LIBRARY)
        or note["drawings"] != flow.entrants(setup, fixture)
        or note["protocol"] != d.PIN
    ):
        raise ValueError("Different fixture or plan")
    data = flow.read(d.TRACES)
    header = {k: v for k, v in note.items() if k not in ("payload", "judgments", "points")}
    if d.c.encode(flow.report(fixture, header, data)) != d.c.encode(note):
        raise ValueError("Different recorded cycles")
    report = d.read(d.AUDIT)
    if d.c.encode(audit.report(note, data, report["drawings"], cycles)) != d.c.encode(report):
        raise ValueError("Different state audit")
    records = drive.archive(plan, None, 10, "check")
    old = controls()
    outcome = result.grade(d.settings(), setup, fixture, old, data, d.f.settings(), records)
    for uid, item in outcome["elastic"].items():
        if uid in old:
            name = setup["drawings"][uid]["name"]
            saved = d.read(d.EARLIER if name in ("reference", "ring") else d.RELAXED)["judgments"][
                name
            ]
        else:
            saved = note["judgments"][uid]
        if d.c.encode(item) != d.c.encode(saved):
            raise ValueError("Unexpected elastic rating")
    return dict(
        version="small-rim-v1",
        plan=plan,
        protocol=d.PIN,
        cycles=cycles,
        audit=checked,
        launches=pin,
        script=d.digest(Path(__file__)),
        scoring=d.digest(Path(result.__file__)),
        **outcome,
    )


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("plan", "cycles", "audit", "drives"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--out", type=Path, default=d.RESULTS)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = grade(a.plan, a.cycles, a.audit, a.drives)
    if a.record:
        with a.out.open("x") as f:
            d.json.dump(doc, f, allow_nan=False, indent=2)
            f.write("\n")
    elif d.c.encode(d.read(a.out)) != d.c.encode(doc):
        raise ValueError("Different joint results")
    print("graded", d.digest(a.out))


if __name__ == "__main__":
    main()
