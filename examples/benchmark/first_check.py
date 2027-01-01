"""Test whether one extra hint per edit can improve a 128-call repair policy.

No NumPy or model installation needed. Use ordinary inspect-design and
inspect-test answer files. Omit either file to try the other priority alone.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

if __package__:
    from . import one_sweep as game
else:
    import one_sweep as game


def proposals(data, raw, field):
    """Require a complete legal submission. Never fill in a missing model answer."""
    if field not in ("move", "checks") or len(raw) > 4194304:
        raise ValueError("Unrecognized file or size")
    role = "designer" if field == "move" else "tester"
    ids = {f"inspect.{role}.{i:04d}": i for i in range(game.COUNT)}
    answers = [None] * game.COUNT
    lines = raw.split(b"\n")
    if lines and not lines[-1]:
        lines.pop()
    if len(lines) != game.COUNT:
        raise ValueError("Require one response for every original gear")
    for line in lines:
        if len(line) > 4096:
            raise ValueError("Oversized response")
        item = game.parse(line)
        if type(item) is not dict or set(item) != {"id", field} or type(item["id"]) is not str:
            raise ValueError("Wrong response fields")
        i = ids.pop(item["id"], None)
        if i is None:
            raise ValueError("Unexpected or repeated question ID")
        a = item[field]
        if field == "move":
            answers[i] = game.bound(a, game.EDITS)
        else:
            if type(a) is not list or len(a) != game.EDITS:
                raise ValueError("One nomination required per proposal")
            old = game.mask(data["drafts"][i][1], 16)
            if any(not old >> game.bound(k, game.BUDGET) & 1 for k in a):
                raise ValueError("Each check must nominate a passing start")
            answers[i] = tuple(a)
    return tuple(answers)


def promote(seq, first):
    if first is None:
        yield from seq
    else:
        yield first
        for x in seq:
            if x != first:
                yield x


def priorities(initial, chosen=None, checks=None, reverse=False):
    """Choose a schedule using only information available before the first payment."""
    working = set(initial["working"])
    reserve = set(initial["reserve"])
    if chosen is not None:
        game.bound(chosen, game.EDITS)
    if checks is not None and (
        len(checks) != game.EDITS or any(game.bound(n, game.BUDGET) not in working for n in checks)
    ):
        raise ValueError("Bad nomination")
    order = sorted(working - reserve, reverse=reverse)
    order.extend(sorted(reserve, reverse=reverse))
    order.extend(sorted(set(range(128)) - working, reverse=reverse))
    for move in promote(sorted(range(48), reverse=reverse), chosen):
        hint = None if checks is None else checks[move]
        yield move, promote(order, hint)


def run(data, i, moves=None, checks=None, *, reverse=False):
    g = game.Sweep(data, i)
    if g.done:
        return g
    choice = None if moves is None else moves[i]
    hints = None if checks is None else checks[i]
    for edit, starts in priorities(g.start(), choice, hints, reverse):
        for launch in starts:
            feedback = g.step(edit, launch)
            if feedback["done"]:
                return g
            if feedback["rejected"]:
                break
    raise ValueError("Unfinished game")


def outcome(g):
    """Cost, attempts, chosen edit and demonstrated gain, or -1 twice without proof."""
    if not g.done:
        raise ValueError("Finish the game before scoring")
    return len(g.calls), len(g.used), *(g.proof or (-1, -1))


def summary(rows):
    verified = [(k, n) for k, n, m, _ in rows if m >= 0]
    return dict(
        drafts=len(rows),
        verified=len(verified),
        first=sum(n == 1 for k, n in verified),
        later=sum(n > 1 for k, n in verified),
        final=sum(k == 128 for k, n in verified),
        attempts=sum(r[1] for r in rows),
        calls=sum(r[0] for r in rows),
    )


def contest(data, moves=None, checks=None, *, reverse=False, backwards=False):
    """Summarize in original question order, even on a reverse replay."""
    rows = []
    records = []
    for i in sorted(range(game.COUNT), reverse=backwards):
        g = run(data, i, moves, checks, reverse=reverse)
        rows.append(outcome(g))
        records.append(g.packed())
    if backwards:
        rows.reverse()
        records.reverse()
    return dict(**summary(rows), tape=hashlib.sha256(b"".join(records)).hexdigest()), rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=game.FILE)
    parser.add_argument("--moves", type=Path, help="inspect-design answers.jsonl")
    parser.add_argument("--checks", type=Path, help="inspect-test answers.jsonl")
    parser.add_argument(
        "--reverse", action="store_true", help="Reverse numeric ties and unused edits"
    )
    parser.add_argument("--draft", type=int, help="Play one draft instead of all 2048")
    parser.add_argument("--save", type=Path, help="Write a new One more start log for one draft")
    args = parser.parse_args(argv)
    if args.save and args.draft is None:
        parser.error("Choose a draft to save")
    try:
        data = game.load(args.data)
        streams = {}
        source = {}
        for name, file, key in (("moves", args.moves, "move"), ("checks", args.checks, "checks")):
            if file is not None:
                raw = game.limited(file, 4194304)
                source[name] = game.digest(raw)
                streams[name] = proposals(data, raw, key)
        if args.draft is None:
            result = contest(data, **streams, reverse=args.reverse)[0]
        else:
            m = run(data, args.draft, **streams, reverse=args.reverse)
            if args.save:
                with args.save.open("x", encoding="utf-8") as fp:
                    print(game.canonical(m.record()), file=fp)
            result = m.status()
        print(game.canonical(dict(**result, reverse=args.reverse, sources=source, screen=game.PIN)))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
