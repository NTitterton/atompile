"""Prepare a local, immutable-layout dataset directory without contacting the Hub."""

import argparse
from pathlib import Path

from atompile.cli import DATA
from atompile.fetch import digest
from atompile.release import stage

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--inventory", type=Path, default=Path("artifacts/inventory"))
    p.add_argument("--geometry-index", type=Path)
    p.add_argument("--overlap", type=Path)
    p.add_argument("--quality", type=Path)
    p.add_argument("--ani-reference", type=Path)
    p.add_argument("--ani-labels", type=Path)
    p.add_argument("--tasks", type=Path)
    p.add_argument("--task-report", type=Path)
    p.add_argument("--machines", action="store_true")
    p.add_argument("--briefs", type=Path)
    p.add_argument("--cycles", type=Path)
    p.add_argument("--retrofit", type=Path)
    p.add_argument("--spindown", type=Path)
    p.add_argument("--drift", type=Path)
    p.add_argument("--drift-frames", type=Path)
    p.add_argument("--md22-motion", type=Path)
    p.add_argument("--revisions", type=Path)
    p.add_argument("--integrated", type=Path)
    p.add_argument("--cycle-filter", type=Path)
    p.add_argument("--drive-environment", type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--spectra", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--teeth", type=Path)
    p.add_argument("--endurance", type=Path)
    p.add_argument("--mount-game", type=Path)
    p.add_argument("--confirmation", type=Path)
    p.add_argument("--speed", type=Path)
    p.add_argument("--assembly", type=Path)
    p.add_argument("--library", type=Path)
    p.add_argument("--edits", type=Path)
    p.add_argument("--powered", type=Path)
    p.add_argument("--idler", type=Path)
    p.add_argument("--shaft", type=Path)
    p.add_argument("--duty", type=Path)
    p.add_argument("--torque", type=Path)
    p.add_argument("--radial", type=Path)
    p.add_argument("--coupled", type=Path)
    p.add_argument("--large", type=Path)
    p.add_argument("--long-drive", type=Path)
    p.add_argument("--large-motor", type=Path)
    p.add_argument("--reducer", type=Path)
    p.add_argument("--commission", type=Path)
    p.add_argument("--mobile", type=Path, nargs="+")
    p.add_argument("--contacts", type=Path)
    p.add_argument("--thermal", type=Path)
    p.add_argument("--ensemble", type=Path)
    p.add_argument("--evidence", type=Path)
    p.add_argument("--direction", type=Path)
    p.add_argument("--steps", type=Path)
    args = p.parse_args()
    if bool(args.tasks) != bool(args.task_report):
        p.error("Specify both the task directory and its report")
    out = stage(
        args.dest,
        args.data,
        args.inventory,
        geometry_index=args.geometry_index,
        overlap=args.overlap,
        quality=args.quality,
        ani_reference=args.ani_reference,
        ani_labels=args.ani_labels,
        tasks=args.tasks,
        task_report=args.task_report,
        machines=args.machines,
        briefs=args.briefs,
        cycles=args.cycles,
        retrofit=args.retrofit,
        spindown=args.spindown,
        drift=args.drift,
        drift_frames=args.drift_frames,
        md22_motion=args.md22_motion,
        revisions=args.revisions,
        integrated=args.integrated,
        cycle_filter=args.cycle_filter,
        drive_environment=args.drive_environment,
        pairs=args.pairs,
        spectra=args.spectra,
        frozen=args.frozen,
        teeth=args.teeth,
        endurance=args.endurance,
        mount_game=args.mount_game,
        confirmation=args.confirmation,
        speed=args.speed,
        assembly=args.assembly,
        library=args.library,
        edits=args.edits,
        powered=args.powered,
        idler=args.idler,
        shaft=args.shaft,
        duty=args.duty,
        torque=args.torque,
        radial=args.radial,
        coupled=args.coupled,
        large=args.large,
        long_drive=args.long_drive,
        large_motor=args.large_motor,
        reducer=args.reducer,
        commission=args.commission,
        mobile=args.mobile,
        contacts=args.contacts,
        thermal=args.thermal,
        ensemble=args.ensemble,
        evidence=args.evidence,
        direction=args.direction,
        steps=args.steps,
    )
    print(out["counts"])
    print("Manifest SHA-256", digest(args.dest / "manifest.json"))
