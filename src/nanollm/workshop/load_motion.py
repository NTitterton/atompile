"""Check the exact installed geometry when combining static and moving outcomes."""

from collections import Counter
from dataclasses import replace

from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, loading, repair_load

from . import permanent

STAGES = ("test", "refine", "endurance")
CASES = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")


def rows(data, config):
    for batch in data.batches(config, "test"):
        yield from batch.to_pylist()


def inputs(plan, doc):
    """Use only the frozen roles. Recover the full moving conditions independently."""
    study = plan["study"]
    queries = {}
    for stage in STAGES:
        experiment, builds, tests = permanent.panel(stage, doc)
        if fingerprint(experiment) != plan["panels"][stage]:
            raise ValueError("Different permanent gear evaluation")
        for i, lookup in enumerate(study["calls"]):
            for role, indices in lookup.items():
                (n,) = experiment["groups"][role]
                for j, direction in zip(indices, (1, -1), strict=True):
                    job = study["jobs"][j]
                    build, stress, sign, core = loading.arguments(study, job)
                    if (
                        build != builds[n]
                        or stress != replace(tests[i], pitch=0.0, diameter=0.0)
                        or sign != direction
                        or core != 10
                        or job["installation"] != i
                        or job["labels"] != [f"{i:03}/{role}"]
                    ):
                        raise ValueError("Different stationary mounting or direction")
                queries[f"{stage}.{i:04}", n] = (role, i, builds[n], tests[i])
    if len(queries) != len(study["roles"]) * len(study["calls"]) * len(STAGES):
        raise ValueError("Two different machines were expected")
    return queries


def check_launch(build, stress, entry):
    case = entry["case"]
    if case not in CASES:
        raise ValueError("Unknown launch case")
    trial = stress.trials()[CASES.index(case)]
    stage = entry["id"].split(".")[0]
    expected = dict(
        driver_cut=build.driver,
        follower_cut=build.follower,
        register=build.clock,
        start=stress.start,
        span_angstrom=build.span + trial["span_delta"],
        axial_angstrom=build.axial + trial["axial_delta"],
        load_pn_nm=trial["load_pn_nm"],
        pitch_ps=trial["pitch_ps"],
        sigma_multiplier=trial["scale"],
        cold_start=trial["cold"],
        requested_pitches=game.settings()[stage]["pitches"],
    )
    if any(entry[k] != v for k, v in expected.items()) or type(entry["admissible"]) is not bool:
        raise ValueError("The motion trial used a different machine or physical request")


def outcomes(wanted, panels, measurements):
    selected = {}
    motion = {k: {} for k in wanted}
    for row in panels:
        key = row["id"], row["candidate"]
        if key not in wanted:
            continue
        role, i, b, s = wanted[key]
        if (
            key in selected
            or role not in row["labels"]
            or row["index"] != i
            or game.Build(**row["build"]) != b
            or game.Installation(**row["installation"]) != s
        ):
            raise ValueError("Duplicate or different deployment")
        selected[key] = row
    if selected.keys() != wanted.keys():
        raise ValueError("Missing deployment")
    for row in measurements:
        key = row["id"], row["candidate"]
        if key not in wanted:
            continue
        _, _, b, s = wanted[key]
        check_launch(b, s, row)
        if row["case"] in motion[key]:
            raise ValueError("Duplicate launch")
        motion[key][row["case"]] = row["admissible"]
    failed = {}
    for key, trials in motion.items():
        if set(trials) != set(CASES) or sum(trials.values()) != selected[key]["passed"]:
            raise ValueError("Missing launch or changed pass count")
        role, i, _, _ = wanted[key]
        stage = key[0].split(".")[0]
        failed[role, i, stage] = [case for case in CASES if not trials[case]]
    return failed


def count(entries):
    n = len(entries)
    held = sum(x["held"] for x in entries)
    moving = {p: sum(not x["missed"][p] for x in entries) for p in STAGES}
    turned = sum(x["turned"] for x in entries)
    passed = sum(x["held"] and x["turned"] for x in entries)
    return dict(
        installations=n,
        held=held,
        by_panel=moving,
        all_moving=turned,
        both=passed,
        only_stationary=held - passed,
        only_moving=turned - passed,
        neither=n - held - turned + passed,
        hold_faults=dict(Counter(k for x in entries for tests in x["failed"] for k in tests)),
    )


def compare(study, states, missed):
    if len(states) != len(study["jobs"]):
        raise ValueError("Missing signed trials")
    roles = study["roles"]
    sets = {r: [] for r in roles}
    for i, lookup in enumerate(study["calls"]):
        for name in roles:
            trials = [states[k] for k in lookup[name]]
            if len(trials) != 2 or any(v["accepted"] == bool(v["failed"]) for v in trials):
                raise ValueError("Expected two signed outcomes")
            starts = {stage: missed[name, i, stage] for stage in STAGES}
            sets[name].append(
                dict(
                    index=i,
                    static_ids=lookup[name],
                    failed=[t["failed"] for t in trials],
                    held=all(t["accepted"] for t in trials),
                    missed=starts,
                    turned=not any(starts.values()),
                )
            )

    def paired(role):
        return repair_load.pairs(
            [x["held"] for x in sets["trained"]], [x["held"] for x in sets[role]]
        )

    return dict(
        primary=paired("original"),
        controls={k: paired(k) for k in ("rule", "trained_intact")},
        counts={k: count(v) for k, v in sets.items()},
        records=sets,
    )
