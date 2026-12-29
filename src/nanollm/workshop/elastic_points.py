"""Flatten the prescribed elastic tests without discarding any saved states."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from atompile import elastic_gears as api
from atompile import gear_states, sector_tables

from . import body_archive as archive
from . import flex_panel
from .body_archive import BOOL, FLOAT, INT, LONG, SITES, TEXT, VECTOR, encoded

R = Path("reports")
C = Path("configs")
LIMITS = ("compliance", "sector-flex")
TRIALS = pa.schema(
    dict(
        id=TEXT,
        study=TEXT,
        fixture=TEXT,
        arcs=pa.list_(INT),
        body_carbons=SITES,
        carbon_sha256=TEXT,
        pair_mDa=LONG,
        sites=INT,
        offset=LONG,
        planned=INT,
        saved=INT,
        failure=TEXT,
        finish_json=TEXT,
        result_json=TEXT,
        metadata_json=TEXT,
    )
)
READINGS = pa.schema(
    dict(
        id=TEXT,
        index=INT,
        step=TEXT,
        sector=INT,
        torque_pN_nm=INT,
        state_sha256=TEXT,
        measured=BOOL,
        **{k: FLOAT for k in (*api.COMMON, *api.RIGID_FIELDS, *api.FREE_FIELDS)},
        external_force_pN=pa.list_(FLOAT),
        contacts_json=TEXT,
        solver_json=TEXT,
    )
)
STATES = pa.schema(
    dict(id=TEXT, index=INT, state_sha256=TEXT, positions_angstrom=VECTOR, forces_eV_A=VECTOR)
)


def report(name):
    return archive.read(R / (name + ".json"))


def settings():
    return {k: archive.read(C / (k + ".json")) for k in LIMITS}


@dataclass
class TestRun:
    trial: dict
    scalar: list
    files: list

    def states(self, root):
        n = self.trial["sites"]
        for r, f in zip(self.scalar, self.files, strict=True):
            path = root / f
            if (
                root.resolve() != root
                or path.resolve() != path
                or not path.is_file()
                or path.stat().st_size != 48 * n
            ):
                raise ValueError("Unexpected atomic state")
            data = gear_states.array(n, path.read_bytes(), r["state_sha256"])
            yield dict(
                id=r["id"],
                index=r["index"],
                state_sha256=r["state_sha256"],
                positions_angstrom=data[:, :3].tolist(),
                forces_eV_A=data[:, 3:].tolist(),
            )


def sample(name, i, step, original):
    tag, arc, t = step
    fields = dict(id=name, index=i, step=tag, sector=arc, torque_pN_nm=t)
    result = {k: None for k in READINGS.names}
    if isinstance(original, str):
        return dict(result, **fields, state_sha256=original, measured=False)
    result.update(
        **fields,
        measured=True,
        solver_json=encoded(original["solver"]),
        contacts_json=encoded(original["contacts"]),
        state_sha256=original["state_sha256"],
    )
    for k in (
        *api.COMMON,
        *(api.RIGID_FIELDS if arc is None else (*api.FREE_FIELDS, "external_force_pN")),
    ):
        result[k] = original[k]
    if api.observation(result, arc is None) != original:
        raise ValueError("Point changed during conversion")
    return result


def build(
    study,
    fixture,
    name,
    arcs,
    ids,
    sha,
    pair,
    sites,
    measurements,
    files,
    metadata,
    *,
    failure=None,
    finish=None,
):
    if (
        type(name) is not str
        or not name
        or pair <= 0
        or sites <= 0
        or archive.c.stamp(ids) != sha
        or ids != sorted(set(ids))
        or len(measurements) != len(files)
        or len(set(files)) != len(files)
    ):
        raise ValueError("Invalid identity or point count")
    trial = dict(
        study=study,
        fixture=fixture,
        id=name,
        arcs=arcs,
        body_carbons=ids,
        carbon_sha256=sha,
        pair_mDa=pair,
        sites=sites,
        saved=len(measurements),
        offset=0,
        failure=failure,
        finish_json=None if finish is None else encoded(finish),
        metadata_json=encoded(metadata),
    )
    plan = api.schedule(trial)
    trial["planned"] = len(plan)
    if (
        len(measurements) > len(plan)
        or (len(measurements) == len(plan)) != (failure is None)
        or (finish is not None) != (fixture == "restart" and len(measurements) >= 2)
    ):
        raise ValueError("Unexpected prefix or zero offset")
    records = [sample(name, i, plan[i], m) for i, m in enumerate(measurements)]
    restored = api.inspect_readings(trial, records)
    trial["result_json"] = encoded(api.grade(trial, restored, settings()))
    return TestRun(trial, records, files)


def lighter():
    previous = report("lighter-gears")
    history = report("lighter-response")
    for name, r in history["drawings"].items():
        seed, arm, floor = r["entries"][0]
        selected = previous["selection"][str(seed)][arm]["choices"][str(floor)]
        paths = [Path("nominee-points") / name / f"{r['source']}.{i}.bin" for i in range(9)]
        case = build(
            "lighter",
            "rigid",
            name,
            [],
            selected["removed_carbon_ids"],
            r["carbon_sha256"],
            r["pair_mDa"],
            r["atoms"],
            history["readings"][name],
            paths,
            dict(parent=r["source"], proposal=r["proposal"], entries=r["entries"]),
        )
        if case.trial["result_json"] != encoded(history["judgments"][name]):
            raise ValueError("Changed Lighter result")
        yield case


def regrow():
    records = report("regrow")
    lineup = report("regrow-choices")["finalists"]
    if set(records["drawings"]) != set(lineup) or set(lineup) != set(records["trials"]):
        raise ValueError("Missing finalist")
    for uid, r in sorted(records["drawings"].items()):
        t = records["trials"][uid]
        paths = [
            Path("regrow-relaxed") / uid / f"{r['key']}.{i}.bin" for i in range(len(t["readings"]))
        ]
        yield build(
            "regrow",
            "rigid",
            uid,
            [],
            lineup[uid]["body"]["body_carbons"],
            uid,
            r["pair_mDa"],
            r["atoms"],
            t["readings"],
            paths,
            dict(parent=r["source"], policies=r["policies"], changed=r["changed"]),
            failure=t["failure"],
        )


def flattened(measurement, arcs):
    result = {"zero": measurement["zero"]}
    if set(measurement["arcs"]) != set(map(str, arcs)):
        raise ValueError("Different loaded arc")
    for j in arcs:
        for r in measurement["arcs"][str(j)]["rows"]:
            name = f"{j}.{r['nominal_pN_nm']}"
            if name in result:
                raise ValueError("Duplicate signed response")
            result[name] = r
    return result


def loaded(
    study,
    fixture,
    name,
    arcs,
    ids,
    sha,
    pair,
    sites,
    data,
    folder,
    meta,
    *,
    failure=None,
    finish=None,
    graph=None,
):
    planned = api.schedule(dict(study=study, fixture=fixture, arcs=arcs))
    names = [q[0] for q in planned[: len(data)]]
    if set(names) != set(data):
        raise ValueError("Unexpected sector load prefix")
    points = [data[k] for k in names]
    files = [graph if graph is not None and k == "graph" else folder / (k + ".bin") for k in names]
    return build(
        study,
        fixture,
        name,
        arcs,
        ids,
        sha,
        pair,
        sites,
        points,
        files,
        meta,
        failure=failure,
        finish=finish,
    )


def control():
    root = Path("reference-resume")
    a = report("sector-reference")["reference"]
    b = report("sector-refined")["reference"]
    c = report("sector-minima")
    pin = archive.c.stamp([])
    pair = 136335168
    for label, record, path in [
        ("graph", a, Path("reference-graph")),
        ("direct", b, root / "direct"),
    ]:
        yield loaded(
            "control",
            "direct",
            label,
            [0],
            [],
            pin,
            pair,
            record["count"],
            flattened(record, [0]),
            path,
            dict(metric=label),
        )
    data = dict(graph=a["zero"], **flattened(c["restart"], [0]))
    yield loaded(
        "control",
        "restart",
        "restart",
        [0],
        [],
        pin,
        pair,
        c["restart"]["count"],
        data,
        root / "restarted",
        dict(metric="projected"),
        finish=c["unloaded_finish"],
        graph=root / "unfinished.bin",
    )


def sectors(restart=False):
    study = "restart" if restart else "direct"
    folder = Path("restart-loaded" if restart else "sector-loaded")
    history = report("sector-restarts-audit" if restart else "sector-flex-audit")["states"]
    panels, menus = flex_panel.group()
    if panels != report("sector-flex-plan")["items"]:
        raise ValueError("Selection changed")
    for q in panels:
        for arm in ("parent", "A") if restart else flex_panel.ARMS:
            uid = q["id"] + "." + arm
            menu = menus[q["id"]]
            rec = history.pop(uid)["record"]
            if (rec["id"], rec["arm"], rec["carbon_sha256"], rec["pair_mDa"]) != (
                q["id"],
                arm,
                q["shapes"][arm],
                q["pair_mDa"],
            ):
                raise ValueError("Changed sector test")
            ids = sector_tables.apply(menu, None if arm == "parent" else arm)
            if restart:
                data = rec["rows"]
            elif rec["failure"]:
                data = {k.removesuffix(".bin"): v for k, v in rec["partial"].items()}
            else:
                data = flattened(rec["measurement"], q["arcs"])
            yield loaded(
                study,
                study,
                uid,
                q["arcs"],
                ids,
                q["shapes"][arm],
                q["pair_mDa"],
                sum(q["counts"][:2]),
                data,
                folder / uid,
                dict(menu=q["id"], arm=arm, seed=q["seed"], branch=q["branch"]),
                failure=rec["failure"],
                finish=rec.get("finish"),
            )
    if history:
        raise ValueError("Unexpected extra drawing")


def runs(study):
    choices = {
        "lighter": lighter,
        "regrow": regrow,
        "control": control,
        "direct": sectors,
        "restart": lambda: sectors(True),
    }
    offset = 0
    for case in choices[study]():
        case.trial["offset"] = offset
        offset += case.trial["saved"]
        yield case


def measurements(cases):
    """Positions and forces are stored separately by trial for selective reads."""
    return (
        pa.Table.from_pylist([c.trial for c in cases], schema=TRIALS),
        pa.Table.from_pylist([row for c in cases for row in c.scalar], schema=READINGS),
    )
