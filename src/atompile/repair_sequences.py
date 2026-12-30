"""Score complete push histories for four equal-mass repairs, tracking a 29-atom patch."""

from __future__ import annotations

from . import load_sequences as seq
from . import steady_patch as anchor

RULES = "8de68c1d05b44a2990309110b4607da32deb962f81915f1e01fe2de018915dc3"
ROLES = tuple(f"edit-{k}" for k in anchor.MOVES)


def validate(cfg, prior):
    if (
        cfg["version"] != "repair-sequences-1"
        or cfg["masses_mDa"] != anchor.task.MASS
        or prior["steady"] != list(anchor.MOVES)
        or prior["full"] != list(anchor.MOVES)
        or cfg["gears"]
        != {f"edit-{k}": prior["bodies"][str(k)]["carbon_sha256"] for k in anchor.MOVES}
        or len(set(cfg["gears"].values())) != 4
    ):
        raise ValueError("Different starting repairs")


def points(trial):
    yield "start", "zero.bin", trial["zero"]["record"]
    for i, item in enumerate(trial["steps"], start=1):
        action = item["pulse"]
        n = seq.torque(item["level"], item["axis"])
        yield f"on-{i}", f"cycle-{i:02d}/{n}.bin", action["record"]
        back = action["release"]
        yield f"off-{i}", f"cycle-{i:02d}/{n}.off.bin", back["record"] if back else None


def shapes(trial, patches, ref):
    expected = {k: rec for k, _, rec in points(trial) if rec is not None}
    if set(expected) != set(patches):
        raise ValueError("Incorrect patch inventory")
    out = {}
    for name, _, rec in points(trial):
        d = None
        if rec is not None:
            val = anchor.lengths(patches[name], rec["state_sha256"])
            d = anchor.patch.compare(*ref, val)
        out[name] = dict(shape=anchor.patch.label(d, 0.25), distance=d)
    unloaded = ["start"] + [f"off-{i}" for i in range(1, 25)]
    under = [f"on-{i}" for i in range(1, 25)]

    def total(keys):
        return sum(key in out and out[key]["shape"] == "A" for key in keys)

    return dict(unloaded=total(unloaded), loaded=total(under), points=out)


def report(cfg, prior, raw, profiles, op, initial, plan):
    validate(cfg, prior)
    if set(raw) != set(ROLES):
        raise ValueError("Missing repair")
    ref = anchor.markers(plan, initial["parent"])
    results = {}
    for role in ROLES:
        name = cfg["gears"][role]
        recorded = raw[role]
        k = role.split("-")[1]
        previous = seq.p.cycles(prior["bodies"][k])
        if set(recorded) != set(seq.MODES) or profiles[name]["mass_mDa"] != anchor.task.MASS:
            raise ValueError("Wrong path or mass")
        paths = {}
        for mode, entry in recorded.items():
            trial = entry["trial"]
            grade = seq.path(
                cfg, trial, role, mode, profiles[name], op, initial["records"], previous
            )
            history = shapes(trial, entry["patches"], ref)
            level, axis = seq.schedule(mode)[0]
            first = initial["patches"][level][name]
            if any(
                entry["patches"][k] != first[v]
                for k, v in [("start", "zero"), ("on-1", axis), ("off-1", axis + ".off")]
            ):
                raise ValueError("Changed first patch")
            paths[mode] = dict(
                summary=grade, patch=history, steady=grade["full"] and history["unloaded"] == 25
            )
        results[role] = dict(
            gear=name,
            full=all(v["summary"]["full"] for v in paths.values()),
            stable=all(v["steady"] for v in paths.values()),
            paths=paths,
        )
    return dict(
        requests=192,
        full=[k for k in ROLES if results[k]["full"]],
        stable=[k for k in ROLES if results[k]["stable"]],
        results=results,
    )
