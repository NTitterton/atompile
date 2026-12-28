"""Replay a published GPT-OSS choice or use its adapter to select a machine on a GPU."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.rival.command import read
from nanollm.workshop import drive_player as player
from nanollm.workshop import drive_selection as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, help="New directory for the decision and simulator requests.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recorded", type=int, metavar="INDEX", help="Read choice 0–47 on CPU.")
    mode.add_argument("--menu", type=Path, help="Run fresh GPU inference on this menu JSON.")
    mode.add_argument("--demo", action="store_true", help="Run the seed 17 example on a GPU.")
    p.add_argument("--policy", choices=data.POLICIES, default="league")
    p.add_argument("--folder", type=Path)
    p.add_argument("--model-sha256", help="Expected model manifest SHA-256. Defaults to the index.")
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--guard-service", action="store_true", help="Pause for local vLLM requests.")
    a = p.parse_args()
    if a.dest.exists() or a.dest.is_symlink():
        p.error("Use a new destination")
    if a.recorded is not None:
        if a.folder or a.model_sha256 or a.checkpoints or a.guard_service:
            p.error("Use model options with --menu or --demo only")
        decision = player.recorded(a.recorded, a.policy)
        source = dict(kind="recorded", request=a.recorded, choices=digest(data.SEAL))
    else:
        from nanollm.posttrain.backbone import CHECKPOINTS
        from nanollm.workshop.drive_package import STAGE

        menu = player.example() if a.demo else player.custom(read(a.menu))
        decision, pin = player.predict(
            menu,
            a.policy,
            a.checkpoints or CHECKPOINTS,
            a.folder or STAGE,
            sha256=a.model_sha256,
            guard=a.guard_service,
        )
        source = dict(kind="inference", model=pin, menu="seed-17" if a.demo else digest(a.menu))
    player.save(a.dest, decision, source)
    print(decision["id"], a.policy, "action", decision["action"], "of", len(decision["scores"]))
    if decision["action"] != decision["full_action"]:
        print("The alternate final block calculation chose", decision["full_action"])
    print(decision["requests"][0]["machine"])
    print("First request", a.dest / "request-0.json")


if __name__ == "__main__":
    main()
