"""Verify 39 Fermi states and export three concentric contact fragments per pose."""

import argparse
from pathlib import Path

import thermal_audit as check
import thermal_size as size

from atompile import thermal
from atompile.fetch import atomic_json, digest


def verify_calculations(folder, coords, partial=False):
    matched = 0
    for key, temp in thermal.cases():
        if partial and not (folder / f"{key}-{temp}K" / "summary.json").is_file():
            continue
        inner = temp == 300 and key in size.INNER
        result = check.audit(folder, coords, key, stationary=True, matched=inner)
        if (
            result["atoms"] != {"1": 30, "2": 57, "3": 115}[key.split("-")[1]]
            or result["electronic_kelvin"] != temp
        ):
            raise ValueError("Wrong shell or temperature")
        matched += 1
        print(key, temp, result["projected_force_ev_a"], result["error_ev_a"], flush=True)
    print(matched, "geometries checked")


def run(args):
    if not args.portable:
        verify_calculations(args.root, args.inputs, args.partial)
    if args.partial:
        return
    if not (args.verify or args.portable):
        report = thermal.build(args.root, args.export, args.contacts)
        atomic_json(args.report, report)
    else:
        info = thermal.validate(args.export, args.contacts)
        report = info["report"]
        if check.read(args.report) != report:
            raise ValueError("Changed published size report")
        if not args.portable:
            for key, temp in thermal.cases():
                for tag, name in thermal.states(key, temp).items():
                    if (
                        digest(args.root / f"{key}-{temp}K" / (tag + ".json"))
                        != info["files"][name]
                    ):
                        raise ValueError("Different saved state")
    for k, case in report["cases"].items():
        print(k, "115 minus 57", case["change_115_minus_57_ev_a"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=size.DEST)
    p.add_argument("--inputs", type=Path, default=Path("runs/electrons/inputs"))
    p.add_argument("--contacts", type=Path, default=thermal.CONTACTS)
    p.add_argument("--export", type=Path, default=thermal.ROOT)
    p.add_argument("--report", type=Path, default=thermal.REPORT)
    m = p.add_mutually_exclusive_group()
    m.add_argument(
        "--verify",
        action="store_true",
        help="Recheck all density matrices and the exported numbers",
    )
    m.add_argument(
        "--partial", action="store_true", help="Check any finished cases during collection"
    )
    m.add_argument(
        "--portable",
        action="store_true",
        help="Use the two published tables and numerical records without raw densities",
    )
    run(p.parse_args())
