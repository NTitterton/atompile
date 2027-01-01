"""One more start. Pay for one observation at a time on 2,048 public gears.

Use the standard library only. Keep the judge in its own process if the
player should see just the messages. These published tests are for practice.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

COUNT = 2048
BUDGET = 128
EDITS = 48
PANEL = (1 << BUDGET) - 1
FILE = Path(__file__).resolve().parent.parent.parent / "site" / "sweeps.js"
PIN = "8d47bc489301b0be36d6ab4eadaef36af25cff85ecaab96c37eb720123dd5d8c"
BYTES = 6_669_342
LOG_LIMIT = 160_000
REPO = "https://github.com/NTitterton/atompile"
METHOD = REPO + "/blob/main/docs/repair-budget.md"
REF = re.compile(
    re.escape(REPO) + r"/blob/(?:main|[a-f0-9]{40}|v[0-9]+\.[0-9]+\.[0-9]+)/docs/repair-budget\.md"
)
SOURCE = (
    "https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3"
)
CREDIT = "Adapted from Tom Moore, Diamond Machine Parts (MIT). Edits by Nick Titterton (CC BY 4.0)."
TERMS = "https://creativecommons.org/licenses/by/4.0/"


def bound(value, size):
    if type(value) is not int or not 0 <= value < size:
        raise ValueError(f"Expected an integer in [0, {size})")
    return value


def change(word, move):
    tooth, index = divmod(bound(move, EDITS), 3)
    c = "0123".replace(word[tooth], "")[index]
    return word[:tooth] + c + word[tooth + 1 :]


def indices(mask):
    return [i for i in range(BUDGET) if mask >> i & 1]


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def limited(file, length):
    if file.is_symlink() or not file.is_file() or file.stat().st_size > length:
        raise ValueError("Use an ordinary file within the size limit")
    with file.open("rb") as stream:
        data = stream.read(length + 1)
    if len(data) > length:
        raise ValueError("Too large")
    return data


def load(file=FILE):
    blob = limited(file, BYTES)
    start = b"window.nanoSweeps="
    if digest(blob) != PIN or not blob.startswith(start) or not blob.endswith(b";\n"):
        raise ValueError("Use the original site/sweeps.js from the gallery")
    return json.loads(blob[len(start) : -2])


def mask(s, length):
    decoded = base64.b64decode(s, validate=True)
    if len(decoded) != length:
        raise ValueError("Wrong launch panel size")
    return int.from_bytes(decoded, "little")


class Sweep:
    """One paid match. The first success on a failed start is the witness."""

    def __init__(self, data, draft):
        self._data = data
        self.draft = bound(draft, COUNT)
        self.word, old, safety, evidence = data["drafts"][self.draft]
        self.old = mask(old, 16)
        self.reserve = mask(safety, 16)
        self._answers = mask(evidence, 16 * EDITS)
        self.dead = PANEL ^ self.old
        self.active = None
        self.gain = None
        self.used = set()
        self.seen = 0
        self.proof = None
        self.done = "perfect" if not self.dead else None
        self.calls = []

    def start(self):
        """Free information. Return new containers so a player cannot change a record."""
        return dict(
            version="one-sweep-1",
            draft=self.draft,
            word=self.word,
            brake_pN_nm=925,
            step_fs=20,
            budget=BUDGET,
            working=indices(self.old),
            reserve=indices(self.reserve),
            starts=[list(x) for x in self._data["starts"]],
            done=self.done,
        )

    def step(self, edit, start):
        """Validate before looking up the single paid bit. Illegal actions spend nothing."""
        bound(edit, EDITS)
        bit = 1 << bound(start, BUDGET)
        if self.done is not None:
            raise ValueError("Match is over")
        if self.active is None:
            if edit in self.used:
                raise ValueError("Cannot retry a rejected edit")
            self.active = edit
            self.used.add(edit)
            self.seen = 0
            self.gain = None
        if self.active != edit:
            raise ValueError("Finish this edit first")
        if self.seen & bit:
            raise ValueError("This launch was already tested on this edit")
        old = bool(self.old & bit)
        if not old and self.gain is not None:
            raise ValueError("Already recovered a failure. Check the remaining passes")
        passed = bool(self._answers >> (BUDGET * edit + start) & 1)
        self.seen |= bit
        self.calls.append((edit, start, passed))
        if passed and not old:
            self.gain = start
        reason = None
        if old and not passed:
            reason = "loss"
        elif self.gain is None and not self.dead & ~self.seen:
            reason = "no_gain"
        elif self.gain is not None and not self.old & ~self.seen:
            self.proof = (edit, self.gain)
            self.done = "verified"
        if reason:
            self.active = None
            self.gain = None
            self.seen = 0
            if len(self.used) == EDITS:
                self.done = "exhausted"
        if self.done is None and len(self.calls) == BUDGET:
            self.done = "budget"
        return dict(
            number=len(self.calls),
            edit=edit,
            start=start,
            passed=passed,
            rejected=reason,
            done=self.done,
            reward=int(self.proof is not None),
        )

    def status(self):
        selected = self.word
        if self.proof is not None:
            selected = change(self.word, self.proof[0])
        return dict(
            draft=self.draft,
            calls=len(self.calls),
            attempts=len(self.used),
            done=self.done,
            score=int(self.proof is not None),
            selected=selected,
            solution=None
            if self.proof is None
            else dict(edit=self.proof[0], start=self.proof[1], word=selected),
        )

    def record(self, team="manual", method=METHOD):
        """Use the same log format as the browser, also for incomplete games."""
        rows = []
        for i, (m, s, y) in enumerate(self.calls):
            row = dict(
                number=i + 1,
                edit=m,
                word=change(self.word, m),
                start=s,
                setting=list(self._data["starts"][s]),
                original=bool(self.old >> s & 1),
            )
            row["pass"] = y
            rows.append(row)
        initial = self.start()
        del initial["starts"], initial["done"]
        return dict(
            **initial,
            team=team,
            calls=rows,
            confirmed=self.proof is not None,
            solution=self.status()["solution"],
            evidence=self._data["pins"].copy(),
            method=method,
            credit=CREDIT,
            source=SOURCE,
            license=TERMS,
        )

    def comparison(self):
        """Unpaid outcomes become available only after a successful proof."""
        if self.proof is None:
            raise ValueError("A paid proof is required")
        m, w = self.proof

        def delta(old, now):
            added = indices(now & ~old)
            lost = indices(old & ~now)
            return dict(gained=added, lost=lost, same_witness=w in added and not lost)

        rows = {"20": delta(self.old, self._answers >> (128 * m) & PANEL)}
        if self.draft < len(self._data["fine"]):
            both = mask(self._data["fine"][self.draft], 32 * (EDITS + 1))
            for j, key in enumerate(("5", "1.25")):
                before = both >> (128 * j) & PANEL
                after = both >> (256 * (m + 1) + 128 * j) & PANEL
                rows[key] = delta(before, after)
        return rows

    def packed(self):
        if not self.done:
            raise ValueError("Incomplete match")
        values = [2 * (BUDGET * m + s) + y for m, s, y in self.calls]
        return struct.pack("<128H", *values, *([65535] * (128 - len(values))))


def history(data, draft, team):
    bound(draft, COUNT)
    if team not in data["order"]:
        raise ValueError("Unknown team")
    tape = data["tracks"][team]["turns"][draft]
    edit = None
    for code in base64.b64decode(tape, validate=True):
        if code >= 128:
            edit = bound(code - 128, EDITS)
        elif edit is None:
            raise ValueError("Missing edit marker")
        else:
            yield edit, code


def replay(data, draft, team, limit=None):
    g = Sweep(data, draft)
    if limit is not None:
        bound(limit, BUDGET + 1)
    for edit, start in history(data, draft, team):
        if len(g.calls) == limit:
            return g
        g.step(edit, start)
    if g.done is None or (limit is not None and limit != len(g.calls)):
        raise ValueError("No such stop in this recording")
    return g


def recount(data, team):
    """Reproduce the published tapes with every outcome recomputed from the panel."""
    n = attempts = verified = last = single = 0
    tape = hashlib.sha256()
    for draft in range(COUNT):
        g = replay(data, draft, team)
        n += len(g.calls)
        attempts += len(g.used)
        if g.proof is not None:
            verified += 1
            single += len(g.used) == 1
            last += len(g.calls) == BUDGET
        tape.update(g.packed())
    row = dict(
        calls=n,
        attempts=attempts,
        verified=verified,
        last=last,
        single=single,
        sha256=tape.hexdigest(),
    )
    target = data["tracks"][team]
    if any(value != target[k] for k, value in row.items()):
        raise ValueError("Replayed scores disagree for " + team)
    return row


def unique(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError("Duplicate key")
        out[k] = v
    return out


def reject(_):
    raise ValueError("Use JSON integers")


def parse(blob):
    if len(blob) > LOG_LIMIT:
        raise ValueError("Oversized record")
    try:
        return json.loads(
            blob.decode("utf-8"),
            object_pairs_hook=unique,
            parse_float=reject,
            parse_constant=reject,
        )
    except RecursionError as exc:
        raise ValueError("Excessive nesting") from exc


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def validate(data, blob):
    """Accept a real prefix from the offline browser, including its provenance."""
    log = parse(blob)
    if not isinstance(log, dict):
        raise ValueError("Expected a game log")
    game = Sweep(data, log.get("draft"))
    team, method, rows = log.get("team"), log.get("method"), log.get("calls")
    if team != "manual" and team not in data["order"]:
        raise ValueError("Unknown team")
    if type(method) is not str or REF.fullmatch(method) is None:
        raise ValueError("Unrecognized method link")
    if not isinstance(rows, list) or len(rows) > BUDGET:
        raise ValueError("Expected up to 128 calls")
    expected = None if team == "manual" else history(data, game.draft, team)
    for row in rows:
        if type(row) is not dict:
            raise ValueError("Invalid query")
        edit, start = row.get("edit"), row.get("start")
        if expected is not None and next(expected, None) != (edit, start):
            raise ValueError("Does not match the named player")
        game.step(edit, start)
    try:
        if canonical(game.record(team, method)) != canonical(log):
            raise ValueError("Saved play differs from the verified record")
    except RecursionError as exc:
        raise ValueError("Excessive nesting") from exc
    return game


def play(data, draft, choose):
    """Choose an (edit, start) from a free observation and the last reply, if any."""
    match = Sweep(data, draft)
    initial = match.start()
    reply = None
    while match.done is None:
        edit, start = choose(initial, reply)
        reply = match.step(edit, start)
    return match


def exchange(data, draft, stream, output):
    def send(row):
        print(canonical(row), file=output, flush=True)

    game = Sweep(data, draft)
    send(game.start())
    while game.done is None:
        line = stream.readline(1025)
        if not line:
            raise ValueError("Input ended before completion")
        if len(line) > 1024:
            raise ValueError("Oversized request")
        request = parse(line)
        if type(request) is not dict or set(request) != {"edit", "start"}:
            raise ValueError('Send one object with "edit" and "start"')
        send(game.step(**request))
    return game


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=FILE, help="Original sweeps.js")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("show", "play", "replay"):
        arg = sub.add_parser(name)
        arg.add_argument("draft", type=int)
        if name == "replay":
            arg.add_argument("team")
            arg.add_argument("--stop", type=int)
        if name != "show":
            arg.add_argument("--save", type=Path)
    arg = sub.add_parser("check")
    arg.add_argument("log", type=Path)
    arg = sub.add_parser("verify")
    arg.add_argument("team", nargs="?")
    args = parser.parse_args()
    try:
        data = load(args.data)
        if args.cmd == "show":
            value = Sweep(data, args.draft).start()
        elif args.cmd == "verify":
            teams = [args.team] if args.team else data["order"]
            value = {name: recount(data, name) for name in teams}
        else:
            if args.cmd == "play":
                g = exchange(data, args.draft, sys.stdin.buffer, sys.stdout)
            elif args.cmd == "check":
                g = validate(data, limited(args.log, LOG_LIMIT))
            else:
                g = replay(data, args.draft, args.team, args.stop)
            if getattr(args, "save", None) is not None:
                with args.save.open("x", encoding="utf-8") as fp:
                    print(canonical(g.record(getattr(args, "team", "manual"))), file=fp)
            if args.cmd == "play":
                return
            value = g.status()
            if g.proof is not None:
                value["by_step_fs"] = g.comparison()
        print(canonical(value))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
