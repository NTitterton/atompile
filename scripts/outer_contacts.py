"""Account for every stationary point at the 115-atom boundary, including rejected solutions."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import rejected_contacts as negative

from atompile import contact
from atompile.fetch import atomic_json, digest


def coverage(before, after):
    """Require an explicit, mutually exclusive result for each of the four geometries."""
    if set(before) & set(after):
        raise ValueError("A rejected calculation also has a positive-gap label")
    expected = contact.keyset() - contact.profile_keys()
    if set(before) | set(after) != expected:
        raise ValueError("Incomplete outer shell")
    return sorted(expected)


def reference(root, index, newton, key):
    # Present the alternate solver output and its original inputs as a single
    # read-only tree. Keep the producer used by the scored benchmark unchanged.
    with TemporaryDirectory() as tmp:
        view = Path(tmp)
        for name in ("inputs", "newton-control.json", "line-" + contact.PBE):
            (view / name).symlink_to((root / name).resolve(strict=True))
        (view / contact.PBE).symlink_to((newton / contact.PBE).resolve(strict=True))
        row, _, entry = contact.read_one(view, index, key, contact.PBE)
    if (
        len(row["atom_numbers"]) != 115
        or "-3-" not in key
        or entry["retry"]["solver"]["version"] != "newton-scf-1"
        or entry["retry"]["control"]["sha256"] != digest(newton / "control.json")
    ):
        raise ValueError("Missing large-fragment Newton control")
    return dict(input_sha256=row["input_sha256"], **entry)


def compare(smaller, large, warm):
    output = dict()
    if large is not None:
        output["newton_minus_57_ev_a"] = large["projected_ev_a"] - smaller["projected_ev_a"]
    if warm is not None:
        output["fractional_minus_57_ev_a"] = (
            warm["projected_force_ev_a"] - smaller["projected_ev_a"]
        )
        if large is not None:
            output["fractional_minus_newton_ev_a"] = (
                warm["projected_force_ev_a"] - large["projected_ev_a"]
            )
    return output


def build(root, newton, logs, thermal=None):
    index = contact.load(root / "inputs/index.json")
    control = root / "newton-control.json"
    if digest(control) != digest(newton / "control.json"):
        raise ValueError("Changed Newton control")
    failures = {}
    for log in logs:
        k, v = negative.rejection(log, root, index, control)
        if k in failures:
            raise ValueError("Repeated convergence failure")
        failures[k] = v
    successes = {
        k: reference(root, index, newton, k)
        for k in sorted(contact.keyset() - contact.profile_keys())
        if (newton / contact.PBE / f"{k}.json").exists()
    }
    keys = coverage(successes, failures)
    cases = {}
    for key in keys:
        inner = key.replace("-3-", "-2-")
        row, _, small = contact.read_one(root, index, inner, contact.PBE)
        if len(row["atom_numbers"]) != 57 or not small["force_check_error_ev_a"] < 0.005:
            raise ValueError("Missing inner force control")
        passed = successes.get(key)
        temp = None
        if thermal is not None:
            import thermal_audit

            temp = thermal_audit.audit(thermal, root / "inputs", key, stationary=True)
            if temp["source"] != index["files"][key] or temp["electronic_kelvin"] != 300:
                raise ValueError("Other fragment or electronic temperature")
        cases[key] = dict(
            reference_57=dict(
                key=inner,
                projected_ev_a=small["projected_ev_a"],
                force_check_error_ev_a=small["force_check_error_ev_a"],
                sha256=small["sha256"],
            ),
            integer=passed,
            rejection=failures.get(key),
            fractional=temp,
            changes=compare(small, passed, temp),
        )
    return dict(
        scheme="outer-fragments-v1",
        method=contact.PBE,
        atoms=115,
        analysis="diagnostic",
        positive_gap=len(successes),
        excluded=len(failures),
        fractional_checked=len(keys) if thermal else 0,
        cases=cases,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rejected_logs", type=Path, nargs="*")
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--newton", type=Path, default=Path("runs/electrons-newton"))
    p.add_argument("--thermal", type=Path)
    p.add_argument("--report", type=Path, default=Path("reports/outer-contacts.json"))
    args = p.parse_args()
    doc = build(args.root, args.newton, args.rejected_logs, args.thermal)
    atomic_json(args.report, doc)
    for k, v in doc["cases"].items():
        print(k, "positive gap" if v["integer"] else "excluded", v["changes"])
