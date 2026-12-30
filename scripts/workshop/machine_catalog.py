"""Choose measured hydrocarbon pairs under specified limits. Print one result per geometry."""

import json
from argparse import ArgumentParser
from pathlib import Path

from atompile import machine_catalog as mc


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("reports"))
    p.add_argument("--lineup", choices=mc.LINEUPS, default=mc.LINEUPS[-1])
    p.add_argument("--service", choices=(*mc.MOTORS, "flex"), default="speed")
    p.add_argument("--goal", choices=mc.OBJECTIVES)
    p.add_argument(
        "--compliant",
        action="store_true",
        help="Also require a separate pass in the original static cycles",
    )
    p.add_argument(
        "--mass-da", type=float, dest="mass_Da", help="Maximum total mass of driver and follower"
    )
    p.add_argument(
        "--diameter-nm", type=float, help="Maximum follower diameter swept by atom centers"
    )
    p.add_argument(
        "--width-nm", type=float, help="Maximum assembly width along the shaft separation"
    )
    p.add_argument(
        "--brake",
        type=float,
        dest="brake_pN_nm",
        choices=mc.LOADS,
        help="Nominal resisting torque setting",
    )
    p.add_argument(
        "--min-torque",
        type=float,
        dest="min_torque_pN_nm",
        help="Minimum measured torque floor in pN nm",
    )
    p.add_argument("--mount", choices=("fixed", "closer"))
    p.add_argument("--top", type=int, default=5, help="How many qualifying geometries to show")
    p.add_argument(
        "--json", action="store_true", help="Print all matching geometries and input digests"
    )
    args = vars(p.parse_args(argv))
    top = args.pop("top")
    full = args.pop("json")
    if top <= 0:
        p.error("Use a positive count")
    if not args["goal"]:
        args["goal"] = "mass" if args["service"] == "flex" else "torque"
    try:
        data = mc.catalog(args.pop("root"), lineup=args.pop("lineup"))
        result = mc.screen(data, **args)
    except (OSError, KeyError, ValueError) as exc:
        p.error(str(exc))
    if full:
        print(
            json.dumps(
                dict(criteria=args, sources=data["sources"], inventory=data["inventory"], **result),
                indent=2,
                allow_nan=False,
            )
        )
        return
    print(
        f"{result['qualified_shapes']} qualifying shapes among {result['filtered_shapes']} measured within limits"
    )
    print(
        "Isolated compliance",
        " · ".join(f"{n} {k}" for k, n in result["compliance_counts"].items()),
    )
    if result["best_passing_starts"] is not None:
        print(
            f"Best paired starts {result['best_passing_starts']}/{result['starts']} across {result['examined_settings']} eligible settings"
        )
    if not result["ranked"]:
        print("No qualifying design")
        return
    print(f"{result['tied_at_best']} at the best {args['goal']}")
    for r in result["ranked"][:top]:
        print(
            f"{r['name']} · {r['mass_Da']:,.3f} Da · diameter {r['diameter_nm']:.6f} nm · "
            f"width {r['width_nm']:.6f} nm · {r['mount']} · isolated flex {r['compliance']}"
        )
        if r["brake_pN_nm"] is not None:
            print(
                f"  {args['service']} · brake {r['brake_pN_nm']:g} pN nm · "
                f"minimum mean torque {r['torque_pN_nm']:.3f} pN nm · "
                f"minimum power {r['power_nW']:.4f} nW · max input {r['input_eV']:.3f} eV"
            )


if __name__ == "__main__":
    main()
