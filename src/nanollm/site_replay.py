"""Read recorded native-site predictions only for an identical frame and prompt."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

from . import local_axes, sites

FORMAT = "native-contact-predictions-v1"


def key(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def save(path: Path, data):
    content = json.dumps(
        dict(sha256=key(data), data=data), separators=(",", ":"), allow_nan=False
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(content, mtime=0))


def load(path):
    with gzip.open(path, "rb") as file:
        raw = file.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("Oversized contact recording")
    obj = json.loads(raw)
    data = obj["data"]
    if (
        obj["sha256"] != key(data)
        or data["version"] != FORMAT
        or len(data["frames"]) != 4
        or len(data["predictions"]) != 512
    ):
        raise ValueError("Different or damaged contact recordings")
    return data


def lookup(data, frame, query, rotations):
    fragment = data["frames"].get(frame)
    record = data["predictions"].get(f"{fragment}/{query.center}/{query.task}")
    if (
        fragment is None
        or record is None
        or rotations not in (1, 24)
        or hashlib.sha256(query.render().encode()).hexdigest() != record["prompt_sha256"]
    ):
        raise ValueError("Use an archived XYZ file, a native center and the original site question")
    if query.reference and query.reference["answer"] != record["target"]:
        raise ValueError("Archived reference and geometry disagree")
    result = dict(
        designer_sha256=data["designer"],
        verification=data["verification"],
        source_site=record["source_site"],
        fragment=fragment,
        measured_answer=record["target"],
    )
    for label, method in (("pretrained", "pretrained"), ("prediction", "selected")):
        item = record[method]
        if rotations == 24 and item["rotations"] != 24:
            raise ValueError("Only the three contact atoms have all 24 orientations")
        prefix = "identity_" if rotations == 1 else ""
        choice = item[prefix + "answer"]
        p = item[prefix + "conditional"]
        if (
            set(p) != set(query.options)
            or any(not 0 <= v <= 1 for v in p.values())
            or abs(sum(p.values()) - 1) > 1e-5
            or max(query.options, key=p.get) != choice
        ):
            raise ValueError("Invalid site probabilities")
        decision = dict(answer=choice, conditional=p, rotations=rotations)
        if rotations == item["rotations"]:
            decision.update(
                {
                    field: item[field]
                    for field in (
                        "agreeing_views",
                        "mean_legal_mass",
                        "mean_total_variation",
                        "unconstrained_legal_count",
                    )
                }
            )
        if query.task == "force":
            j = local_axes.NAMES.index(choice)
            changes = record["energy_change_ev"]
            if any(len(row) != 6 or not all(map(math.isfinite, row)) for row in changes):
                raise ValueError("Invalid energy steps")
            decision["xtb_displacements"] = [
                dict(step_angstrom=step, change_ev=row[j])
                for step, row in zip(local_axes.STEPS, changes, strict=True)
            ]
        result[label] = decision
    if query.task == "force":
        result["pbe_force_ev_a"] = record["force_ev_a"]
        if local_axes.NAMES[sites.signed_label(record["force_ev_a"])] != record["target"]:
            raise ValueError("Incorrect PBE reference direction")
    return result
