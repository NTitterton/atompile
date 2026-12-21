"""Select symmetric control windows or summarize independently replayed flexible trials."""

import argparse

from nanollm.gears import policy_windows

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "report"))
    args = p.parse_args()
    if args.action == "select":
        print(policy_windows.build())
    else:
        result = policy_windows.report()
        print(result["primary_means_nn"], result["average_change_nn"])
