"""Train or verify the follow-up policy for a known large motor."""

import argparse

from atompile.fetch import digest
from nanollm.transmission import commission, commission_choices

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "inputs", "verify"])
    args = p.parse_args()
    root = commission.ROOT
    if args.mode == "fit":
        from nanollm.transmission.commission_fit import fit

        print("seal", fit())
    else:
        spec = commission.settings()
        stamp = digest(root / "recipe.json")
        if spec != commission.read(root / "recipe.json"):
            raise ValueError("Different source or plan")
        if args.mode == "inputs":
            d = commission_choices.inputs(root, spec, stamp)
            print("Supervision baseline", d.fixed)
            for r, y in d.rewards.items():
                print(
                    r,
                    len(y),
                    "informative",
                    int((y.max(1) > y.min(1)).sum()),
                    "oracle",
                    float(y.max(1).mean()),
                )
        else:
            print("verified", commission_choices.locked(root, spec, stamp))
