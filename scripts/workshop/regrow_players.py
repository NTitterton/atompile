"""Generate the Regrow paths or recheck the original decisions independently."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.workshop import regrow_players as ai

tape = ai.tape
sim = tape.sim
r = sim.r


def seal(args, history, summary, decoder, codec, language):
    rec = tape.report(history, summary, decoder)
    obs = tape.recover(history, rec)
    ai.inspect(history, obs, decoder, codec, language)
    raw = r.c.encode(history)
    if len(raw) > r.q.LIMIT:
        raise ValueError("Excessive history")
    ai.cache.budget(args.paths.parent, args.reserve_gb, r.q.LIMIT + 2_000_000)
    if args.paths.exists():
        if r.c.encode(r.q.read(args.paths)) != raw:
            raise ValueError("History already exists and differs")
    else:
        with args.paths.open("xb") as out:
            out.write(gzip.compress(raw, mtime=0))
    ai.cache.budget(args.report.parent, args.reserve_gb, 2_000_000)
    atomic_json(args.report, rec)
    return digest(args.report)


def generate(args):
    if (
        args.report.is_symlink()
        or args.report.exists()
        or args.paths.is_symlink()
        or args.report.resolve() == args.paths.resolve()
        or args.cache.is_symlink()
    ):
        raise ValueError("Use a fresh report and a dedicated state directory")
    for path in (args.paths, args.report):
        ai.cache.budget(path.parent, args.reserve_gb, r.q.LIMIT + 2_000_000)
    plan, skip = sim.setup()
    with ai.league.lock(args.cache, verify=False):
        ai.cache.budget(args.cache, args.cache_reserve_gb, 10_000_000)
        with ai.inference(args.players, args.checkpoints, args.guard_service) as net:
            request = ai.Requests(args.cache, net, args.cache_reserve_gb)
            history, summary = sim.play(plan, skip, request, progress=sim.progress)
        return seal(args, history, summary, request.description(), net.codec, net.language)


def verify(args):
    history, receipt, obs = tape.read(args.seal, source=args.report, paths=args.paths)
    if args.action == "replay":
        if args.proof.is_symlink():
            raise ValueError("Unexpected replay destination")
        ai.cache.budget(args.proof.parent, args.reserve_gb, 200_000)
        with ai.inference(args.players, args.checkpoints, args.guard_service) as net:
            proof = ai.repeat(net, history, receipt, obs)
        proof["choices"] = args.seal
        ai.league.ensure(args.proof, proof, verify=args.proof.exists())
        return digest(args.proof)
    codec, info = ai.language(args.players, args.checkpoints)
    ai.inspect(history, obs, receipt["decoder"], codec, info)
    if args.action == "verify":
        summary = sim.replay(history)
        if r.c.encode(tape.report(history, summary, receipt["decoder"])) != r.c.encode(receipt):
            raise ValueError("Different proposals or finalists")
    return args.seal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("play", "verify", "check", "replay"))
    p.add_argument("--seal", required=True)
    p.add_argument("--cache", type=Path, default=r.OUTPUT)
    p.add_argument("--cache-reserve-gb", type=float, default=10)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--report", type=Path, default=r.REPORT)
    p.add_argument("--paths", type=Path, default=r.PATHS)
    p.add_argument("--proof", type=Path, default=ai.REPLAY)
    p.add_argument("--players", type=Path, default=ai.FOLDER)
    p.add_argument("--checkpoints", type=Path, default=ai.backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    args = p.parse_args()
    if args.action == "play":
        if args.seal != sim.START:
            p.error("Play starts with the published input hash")
        stamp = generate(args)
    else:
        stamp = verify(args)
    print(args.action, stamp, flush=True)


if __name__ == "__main__":
    main()
