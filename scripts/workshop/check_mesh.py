"""Reconcile the full loaded-gear inventory with moment checks from fresh engines."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

from atompile import mesh_results as score
from nanollm.workshop import mesh_trials as data


def read(plan, requests):
    if data.digest(data.REPORT) != requests:
        raise ValueError("Verify both runs first")
    spec = SimpleNamespace(plan=plan, stage="check", records=data.RAW, out=data.REPORT)
    receipt, items = data.archive(spec)
    return receipt, items


def report(plan, requests, receipt, items):
    graded = score.unpack(data.settings(), items)
    actual = [v for v in items if v["record"]["stop"] is None]
    fields = {
        "force_eV_A": [q["check"]["force_error_eV_A"] for q in actual],
        "energy_eV": [q["check"]["energy_error_eV"] for q in actual],
        "derivative_pN_nm": [q["check"]["error_pN_nm"] for q in actual],
        "reaction_pN_nm": [q["record"]["final"]["contact_error_pN_nm"] for q in actual],
        "mobile_eV_A": [q["record"]["final"]["mobile_eV_A"] for q in actual],
    }
    sites = sum(q["check"]["sites"] for q in actual)
    if (
        2 * len(graded) != receipt["requests"]
        or len(actual) != receipt["states"]
        or receipt["atom_records"] != sites
        or receipt["inputs"]["plan"] != plan
    ):
        raise ValueError("Incomplete or inconsistent panel")
    return dict(
        version="mesh-audit-v1",
        plan=plan,
        record=requests,
        script=data.digest(Path(__file__)),
        checker=data.digest(Path(score.__file__)),
        cases=len(items),
        endpoints=len(actual),
        atom_records=sites,
        state_hash=receipt["states_sha256"],
        maxima={k: max(v, default=None) for k, v in fields.items()},
        optimizer_calls=sum(q["record"]["solver"]["evaluations"] for q in actual),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True)
    p.add_argument("--measurements", required=True)
    p.add_argument("--out", type=Path, default=data.PROOF)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = report(a.plan, a.measurements, *read(a.plan, a.measurements))
    if a.record and (a.out.exists() or a.out.is_symlink()):
        p.error("Use fresh output paths")
    data.scan.write_once(a.out, data.encode(doc), a.verify)
    print("audit", data.digest(a.out))


if __name__ == "__main__":
    main()
