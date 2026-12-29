"""Additional static measurements with different boundary conditions.

Angle diagnostics store scalars. The original states referenced in the
torque differences belong to Gear Bodies or the Lighter split here.
"""

import pyarrow as pa

from atompile import gear_states

from . import body_archive as archive
from .body_archive import FLOAT, INT, LONG, SITES, TEXT, encoded
from .elastic_points import report

TWISTS = pa.schema(
    [
        *archive.TWIST,
        pa.field("seed", LONG),
        pa.field("policy", TEXT),
        pa.field("body_carbons", SITES),
        pa.field("pair_mDa", LONG),
    ]
)
WIDE = pa.schema(
    dict(
        body=TEXT,
        index=INT,
        load_pN_nm=INT,
        angle_mdeg=FLOAT,
        holding_pN_nm=FLOAT,
        energy_eV=FLOAT,
        state_sha256=TEXT,
        angle_limit_mdeg=LONG,
        original_status=TEXT,
        updated_status=TEXT,
        reading_json=TEXT,
        audit_json=TEXT,
        assessment_json=TEXT,
    )
)
PROBE = pa.schema(
    dict(
        body=TEXT,
        index=INT,
        state_sha256=TEXT,
        holding_pN_nm=FLOAT,
        old_pN_nm=FLOAT,
        old_error_pN_nm=FLOAT,
        angles_microrad=pa.list_(INT, 5),
        energy_eV=pa.list_(pa.list_(FLOAT, 2), 5),
        raw_pN_nm=pa.list_(FLOAT, 5),
        corrected_pN_nm=pa.list_(FLOAT, 4),
        error_pN_nm=pa.list_(FLOAT, 4),
    )
)


def twist():
    selected = report("swap-choices")["selection"]
    data = report("swap-twist")["measurements"]
    out = []
    for seed in sorted(selected):
        for policy, q in sorted(selected[seed].items()):
            key = q["carbon_sha256"]
            if key != archive.c.stamp(q["removed_carbon_ids"]):
                raise ValueError("Wrong twist drawing")
            tests = data.pop(key)["trials"]
            if [v["angle_deg"] for v in tests] != [0, -0.1, 0.1, -0.2, 0.2]:
                raise ValueError("Unexpected angle grid")
            for r in tests:
                first = r.get("initial", {})
                final = r.get("refined", {})
                out.append(
                    dict(
                        seed=int(seed),
                        policy=policy,
                        body=key,
                        body_carbons=q["removed_carbon_ids"],
                        pair_mDa=q["pair_mDa"],
                        angle_deg=r["angle_deg"],
                        error=r.get("error"),
                        first_valid=first.get("valid"),
                        first_energy_eV=first.get("energy_eV"),
                        first_mobile_norm_eV_A=first.get("mobile_norm_eV_A"),
                        contacts=final.get("final_contacts"),
                        record_json=encoded(r),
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
    if data or len(out) != 30:
        raise ValueError("Wrong exchange test count")
    return pa.Table.from_pylist(out, schema=TWISTS)


def wide(lighter):
    data = report("lighter-guard" if lighter else "angle-guard")
    out = []
    for name, q in data["cycles"].items():
        for r, audit in zip(q["readings"], q["audit"], strict=True):
            out.append(
                dict(
                    body=name,
                    angle_limit_mdeg=data["limit_mdeg"],
                    original_status=q["original"],
                    updated_status=q["rescored"]["status"],
                    reading_json=encoded(r),
                    audit_json=encoded(audit),
                    assessment_json=encoded(q["rescored"]),
                    **{
                        k: r[k]
                        for k in (
                            "index",
                            "load_pN_nm",
                            "angle_mdeg",
                            "holding_pN_nm",
                            "energy_eV",
                            "state_sha256",
                        )
                    },
                )
            )
    if len(out) != (27 if lighter else 18):
        raise ValueError("Different angle diagnostic")
    return pa.Table.from_pylist(out, schema=WIDE)


def verify_probes(p):
    """Derive five torque estimates from ten independent energy probes."""
    if p["angles_microrad"] != [80, 40, 20, 10, 5]:
        raise ValueError("Different energy grid")
    raw = []
    for angle, (a, b), value in zip(
        p["angles_microrad"], p["energy_eV"], p["raw_pN_nm"], strict=True
    ):
        torque = (a - b) / (2 * (angle / 1e6)) * gear_states.EV_TO_PN_NM
        gear_states.close(torque, value, 1e-10)
        raw.append(torque)
    for first, second, value, error in zip(
        raw[:-1], raw[1:], p["corrected_pN_nm"], p["error_pN_nm"], strict=True
    ):
        extrapolated = (4 * second - first) / 3
        gear_states.close(extrapolated, value, 1e-10)
        gear_states.close(abs(extrapolated - p["holding_pN_nm"]), error, 1e-10)
    gear_states.close(abs(p["old_pN_nm"] - p["holding_pN_nm"]), p["old_error_pN_nm"])


def probes(lighter):
    data = report("lighter-probes" if lighter else "torque-probes")
    history = report("lighter-response" if lighter else "compliance")["readings"]
    out = []
    seen = set()
    for v in data["points"]:
        key = v["body"], v["index"]
        row = history[key[0]][key[1]]
        if key in seen or row["index"] != key[1] or row["holding_pN_nm"] != v["holding_pN_nm"]:
            raise ValueError("Changed torque pairing")
        seen.add(key)
        point = dict(**v, state_sha256=row["state_sha256"], angles_microrad=data["angles_microrad"])
        verify_probes(point)
        out.append(point)
    if len(seen) != (108 if lighter else 99):
        raise ValueError("Different energy diagnostics")
    return pa.Table.from_pylist(out, schema=PROBE)


def observations():
    yield "twists", "practice", twist()
    for tag in ("original", "lighter"):
        yield "wide", tag, wide(tag == "lighter")
        yield "probes", tag, probes(tag == "lighter")
