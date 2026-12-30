"""Rebuild the atom-by-atom paths and the positive and negative pulse histories."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from . import elastic_gears as gear
from . import free_states, gear_states
from . import rim_histories as h
from . import rim_responses as prior

sc = h.paths
rr = h.pulses


def inventory(db):
    bank = {}
    for rotor in h.rows(db, "rotors", "geometry"):
        key = rotor["drawing"]
        if key in bank or key != h.signals.identity(rotor):
            raise ValueError("Repeated or changed drawing")
        bank[key] = rotor
    return bank


@dataclass
class Point:
    history: str
    phase: str
    step: str
    index: int
    sector: int
    torque_pN_nm: int
    rotor: dict
    data: np.ndarray
    record: dict

    def ase(self):
        """Bare potential energy and forces. Samples between zeros have no applied load."""
        obs = dict(
            id=self.history,
            index=self.index,
            step=self.step,
            sector=self.sector,
            torque_pN_nm=self.torque_pN_nm,
            measured=True,
            energy_eV=self.record["energy_eV"],
        )
        out = gear.Point(obs, self.rotor, self.data, {}).ase()
        out.info.update(
            phase=self.phase,
            state_sha256=self.record["state_sha256"],
            drawing=self.rotor["drawing"],
        )
        return out


def stored(db, item, phase, count):
    """Extract vectors with Arrow. Avoid converting millions of coordinates to Python lists."""
    if phase not in h.PHASES:
        raise ValueError("Unknown set of states")
    if not count:
        return
    start = item["first_" + ("path" if phase in sc.PATHS else phase)]
    for batch in db.batches("states", phase, offset=start, take=count, batch_size=4):
        for i in range(batch.num_rows):
            row = {
                k: batch.column(k)[i].as_py()
                for k in batch.schema.names
                if k not in ("positions_angstrom", "forces_eV_A")
            }
            pair = []
            for k in ("positions_angstrom", "forces_eV_A"):
                vec = batch.column(k)[i].values.flatten()
                pair.append(vec.to_numpy(zero_copy_only=False).reshape(-1, 3))
            yield row, np.column_stack(pair)


def take(it, item, rotor, phase, step, index, sector, load, obs):
    pair = next(it, None)
    if pair is None:
        raise ValueError("Missing state")
    row, data = pair
    if (
        row["history"],
        row["drawing"],
        row["step"],
        row["index"],
        row["sector"],
        row["torque_pN_nm"],
        row["energy_eV"],
        row["state_sha256"],
    ) != (
        item["history"],
        item["drawing"],
        step,
        index,
        sector,
        load,
        obs["energy_eV"],
        obs["state_sha256"],
    ):
        raise ValueError("Wrong state order or load")
    values = gear_states.array(
        len(rotor["atomic_numbers"]), data.astype("<f8", copy=False).tobytes(), obs["state_sha256"]
    )
    return Point(item["history"], phase, step, index, sector, load, rotor, values, obs)


def end(it):
    if next(it, None) is not None:
        raise ValueError("Trailing state")


def origins(item, rotor, limits, states):
    records, _ = h.origin(item, limits)
    it = iter(states)
    z, x = gear_states.numbers_and_positions(rotor)
    if h.signals.identity(rotor) != item["drawing"] or rotor["drawing"] != item["drawing"]:
        raise ValueError("Changed base coordinates")
    j = item["sector"]
    points = [
        take(
            it,
            item,
            rotor,
            "origin",
            k,
            i,
            j,
            records[k]["record"]["nominal_pN_nm"],
            records[k]["record"],
        )
        for i, k in enumerate(h.ORIGIN)
    ]
    end(it)
    a, p, b = points
    stats = rr.r.contrast(z, x, j, a.data, p.data, b.data, a.record, p.record, b.record)
    prior.compare(stats, records["B"]["audit"])
    header = json.loads(item["header_json"])
    line = sc.Line(z, x, a.data[:, :3], b.data[:, :3], j)
    if header["sites"] != len(z) or header["hub"] != int(line.hub.sum()):
        raise ValueError("Changed support")
    gear_states.close(line.length, header["length_A"], 1e-10)
    gear_states.close(float(np.linalg.norm(line.d, axis=1).max()), header["max_shift_A"], 1e-10)
    return points, line


def check_pulses(item, rotor, arms, line, limits, states):
    z, x = gear_states.numbers_and_positions(rotor)
    rr.grade(item["step"], arms, limits)
    header = json.loads(item["header_json"])
    ea, eb = header["energy_A_eV"], header["energy_B_eV"]
    it = iter(states)
    for arm in rr.schedule(item["step"]):
        start = line.b
        for i, entry in enumerate(arms[arm]):
            row = entry["record"]
            if row is None:
                continue
            j = entry["sector"]
            point = take(it, item, rotor, "pulse", arm, i, j, entry["load"], row)
            check = free_states.compare(z, x, j, row, point.data, start)
            prior.compare(check, entry["audit"])
            y = point.data[:, :3]
            relative = rr.measure(z, line.a, line.b, y, ea, eb, row["energy_eV"])
            prior.compare(relative, entry["relative"])
            if rr.status(entry, limits) != rr.status(dict(entry, relative=relative), limits):
                raise ValueError("Different state class")
            start = y
            yield point
    end(it)


def check_curve(item, rotor, line, curve, phase, states):
    if phase not in sc.PATHS:
        raise ValueError("Unknown curve")
    it = iter(states)
    if curve is None:
        end(it)
        return
    if len(curve) != h.LENGTH:
        raise ValueError("Missing samples")
    # A whole curve contains 65 full states. Verify each segment of eight
    # intervals against its own endpoints, keeping only one segment at once.
    previous = line.a
    buffer = []
    for i, obs in enumerate(curve):
        point = take(it, item, rotor, phase, phase, i, item["sector"], 0, obs)
        y = point.data[:, :3]
        prior.compare(line.measure(i, y, point.data[:, 3:]), obs)
        if phase == "straight":
            if not np.array_equal(y, sc.position(line.a, line.b, None, i)):
                raise ValueError("Moved chord point")
            yield point
        elif i == 0:
            if not np.array_equal(y, previous):
                raise ValueError("Different initial state")
            yield point
        else:
            buffer.append(point)
            if i % sc.SUBDIVISIONS:
                continue
            if i == sc.COUNT and not np.array_equal(y, line.b):
                raise ValueError("Different final state")
            for k, step in enumerate(buffer, 1):
                if not np.array_equal(step.data[:, :3], sc.blend(previous, y, k / sc.SUBDIVISIONS)):
                    raise ValueError("Moved point between knots")
                yield step
            previous = y
            buffer = []
    end(it)


def points(db, item, phase, *, stock=None, limits=None):
    """Load the required reference triple and yield one ordered group of atomic snapshots."""
    if phase not in h.PHASES:
        raise ValueError("Expected origin, pulse, straight or bent")
    if stock is None:
        stock = inventory(db)
    if limits is None:
        limits = h.protocol(db)[0]
    rotor = stock[item["drawing"]]
    initial, line = origins(item, rotor, limits, stored(db, item, "origin", 3))
    if phase == "origin":
        yield from initial
    elif phase == "pulse":
        arms = h.branches(db, item, limits)
        yield from check_pulses(
            item, rotor, arms, line, limits, stored(db, item, "pulse", item["pulse_count"])
        )
    elif item["stop"] is None:
        # Read just the selected curve. h.score compares the two endpoints across curves.
        rows = list(h.subset(db, "samples", phase, item, item["first_path"], h.LENGTH))
        curve = [json.loads(r["record_json"]) for r in rows]
        for row, expected in zip(rows, h.sample_rows(item, curve), strict=True):
            if any(row[k] != v for k, v in expected.items()):
                raise ValueError("Different sample metrics")
        for point in check_curve(
            item, rotor, line, curve, phase, stored(db, item, phase, h.LENGTH)
        ):
            if point.index in (0, sc.COUNT):
                # Path samples used a fresh engine in drawing order. These
                # coordinates must match exactly even if force reductions differ.
                prior_point = initial[0 if point.index == 0 else -1]
                if (
                    not np.array_equal(prior_point.data[:, :3], point.data[:, :3])
                    or np.max(abs(prior_point.data[:, 3:] - point.data[:, 3:])) > 2e-6
                    or abs(prior_point.record["energy_eV"] - point.record["energy_eV"]) > 2e-6
                ):
                    raise ValueError("Different endpoint geometry, forces or energy")
            yield point
