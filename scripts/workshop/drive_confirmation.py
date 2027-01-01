"""Check continuous drives against the immutable Common Drive calibration archive."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import drive_balance as balance
from atompile.fetch import digest

if __package__:
    from . import common_drive as start
else:
    import common_drive as start

api, f, op = start.api, start.f, start.op
fingerprint, encode = start.fingerprint, start.encode
OUTPUTS, PHASES, LIMIT, ARCHIVE = start.OUTPUTS, start.PHASES, start.LIMIT, start.ARCHIVE
sample, store, path = start.sample, start.store, start.path
read, both, closed = start.read, start.both, start.closed
FOLDER = "confirm-balance"


def header(env, stage, pin):
    if stage != "confirm" or not pin:
        raise ValueError("Use the published calibration")
    return dict(
        **start.header(env, stage, pin),
        confirmation=digest(Path(__file__)),
        balance=digest(Path(balance.__file__)),
    )


def view(item):
    return dict(item, rows={k: balance.view(v) for k, v in item["rows"].items()})


def audit(env, item, key, selection):
    return start.audit(env, view(item), key, selection)


def evaluate(env, stage, selection, payload, prior):
    if stage != "confirm" or not selection or not prior:
        raise ValueError("Expected selected mounts and matching calibration trials")
    checked = [view(item) for item in payload]
    return start.evaluate(env, stage, selection, checked, prior)


def run(args, env, selection):
    order = api.layout("confirm", selection)
    root = args.root / FOLDER
    folder = root / args.phase
    again = args.phase == PHASES[1]
    if root.is_symlink() or folder.is_symlink():
        raise ValueError("Use regular run directories")
    if not again and (root / PHASES[1]).exists():
        raise ValueError("Already started the repeat")
    if again:
        closed(root / PHASES[0], order)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, LIMIT * len(order))
    stamp = fingerprint(header(env, "confirm", args.choice))

    def visit(key):
        dest = path(folder, key)
        if not dest.exists():
            if again:
                read(root, PHASES[0], key, stamp)
            f.budget(root, args.reserve_gb, LIMIT * (args.workers + 1))
            item = sample(env, key, selection, again)
            audit(env, item, key, selection)
            store.save(dest, dict(run=stamp, phase=args.phase, key=key, rows=item), LIMIT)
        data = both(root, key, stamp) if again else read(root, args.phase, key, stamp)
        marks = audit(env, data, key, selection)
        return sum(g["steps"] for g in marks.values())

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        count = 0
        for i, steps in enumerate(pool.map(visit, reversed(order) if again else order), 1):
            count += steps
            if i % 8 == 0:
                print("confirm", args.phase, i, "of", len(order), count, "steps", flush=True)
    closed(folder, order)


def collect(args, env, selection):
    root = args.root / FOLDER
    if root.is_symlink():
        raise ValueError("Unexpected link in trajectory folder")
    keys = api.layout(args.stage, selection)
    for phase in PHASES:
        closed(root / phase, keys)
    stamp = fingerprint(header(env, args.stage, args.choice))
    return [both(root, k, stamp) for k in keys]


def report(args, env, selection, prior):
    path = OUTPUTS[args.stage]
    archive = path.with_suffix(".json.gz")
    create = args.phase == "record"
    payload = (
        store.read(archive, ARCHIVE) if args.phase == "check" else collect(args, env, selection)
    )
    grades = evaluate(env, args.stage, selection, payload, prior)
    doc = header(env, args.stage, args.choice)
    if create:
        f.budget(path.parent, args.output_reserve_gb, ARCHIVE)
        store.save(archive, payload, ARCHIVE)
    if encode(store.read(archive, ARCHIVE)) != encode(payload):
        raise ValueError("Changed release or dynamics")
    result = dict(**doc, **grades, archive=digest(archive), payload=fingerprint(payload))
    op.write_once(path, encode(result), not create)
    print(args.stage, digest(path), grades["attempts"], grades["steps"], grades["selection"])

    print(grades["decision"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=(*PHASES, "record", "verify", "check"))
    p.add_argument("--root", type=Path)
    p.add_argument("--choice", required=True)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=8)
    args = p.parse_args()
    args.stage = "confirm"
    if args.phase != "check" and args.root is None:
        p.error("Provide the run directory with the original controls")
    out = OUTPUTS["confirm"]
    if any(
        q.is_symlink() or args.phase == "record" and q.exists()
        for q in (out, out.with_suffix(".json.gz"))
    ):
        p.error("Use fresh regular outputs")
    env = start.prepare(args.phase in PHASES)
    if args.phase in PHASES:
        start.controls(args, env)
    selection, prior = start.locked(env, args.choice)
    if args.phase in PHASES:
        run(args, env, selection)
    else:
        report(args, env, selection, prior)


if __name__ == "__main__":
    main()
