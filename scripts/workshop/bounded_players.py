"""Run or independently verify two implementations of the bounded transfer comparison."""

import argparse
from pathlib import Path

from nanollm.workshop import bounded_players as b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=(*b.STAGES, "record", "verify", "check"))
    for name in ("plan", "dictionary", "fit", "picks"):
        p.add_argument("--" + name)
    for name in ("root", "models", "original", "checkpoints"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--reserve-gb", type=float, default=12)
    a = p.parse_args()
    if a.mode == "check":
        if not a.picks:
            p.error("Need published ballots")
        note, _, _, _ = b.locked(a.picks)
        print(a.picks, note["readouts"], flush=True)
        return
    if not all((a.plan, a.dictionary, a.fit, a.root)) or a.picks:
        p.error("Need frozen menus, prompts and fit")
    if a.mode in b.STAGES:
        if not all((a.original, a.models, a.checkpoints)):
            p.error("Specify both model sets and backbone")
        b.predict(
            a.root,
            a.mode,
            a.original,
            a.models,
            a.checkpoints,
            a.plan,
            a.dictionary,
            a.fit,
            reserve=a.reserve_gb,
        )
        return
    if any((a.models, a.original, a.checkpoints)):
        p.error("Verify logits without a model")
    print(
        b.publish(
            a.root, a.plan, a.dictionary, a.fit, reserve=a.reserve_gb, verify=a.mode == "verify"
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
