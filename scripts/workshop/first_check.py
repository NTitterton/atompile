"""Combine the two verified Inspect submissions under a fixed launch budget."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import runpy
from pathlib import Path

from atombench.files import digest, encode
from atompile import direct_grades as grades
from examples.benchmark import first_check as f

CONFIG = Path("configs/first-check.json")
RULE = "9f101821955aa0f99d7dda9c3fb22113e264d8e7867254463ba5e2b9d6698634"
OUT = Path("reports/first-check.json")
RAW = OUT.with_name(OUT.name + ".gz")
WIDTH = 128
FULL = (1 << WIDTH) - 1


def checked(file, stamp, limit=8_000_000):
    blob = f.game.limited(file, limit)
    if digest(blob) != stamp:
        raise ValueError("Different " + file.name)
    return blob


def settings():
    plan = json.loads(checked(CONFIG, RULE))
    for name, key in plan["sources"].items():
        checked(Path(name), key)
    return plan


def panels(data):
    def as_int(value):
        return int.from_bytes(base64.b64decode(value, validate=True), "little")

    values = []
    for _, a, b, c in data["drafts"]:
        ok, strong = as_int(a), as_int(b)
        if strong & ~ok:
            raise ValueError("Invalid initial grades")
        masks = base64.b64decode(c, validate=True)
        after = tuple(int.from_bytes(masks[k : k + 16], "little") for k in range(0, len(masks), 16))
        if len(after) != 48:
            raise ValueError("Incomplete edit matrix")
        values.append((ok, strong, after))
    return values


def first(bits, down):
    return bits.bit_length() - 1 if down else (bits & -bits).bit_length() - 1


def prefix(mask, i, down):
    """Count set bits through i in the requested direction."""
    if down:
        return (mask >> i).bit_count()
    return (mask & ((2 << i) - 1)).bit_count()


def whole(panel, choice, hints, down):
    """Cross-check paid play by counting the rank of the decisive bit per edit.

    Read the complete edit masks only in the auditor. Avoid the actor's
    turn protocol, ordering generator and transition function.
    """
    ok, strong, after = panel
    weak = ok ^ strong
    missed = ok ^ FULL
    spent = tried = 0
    if not missed:
        return 0, 0, -1, -1
    actions = list(range(47, -1, -1)) if down else list(range(48))
    if choice is not None:
        actions.remove(choice)
        actions.insert(0, choice)
    for move in actions:
        tried += 1
        passes = after[move]
        damage = ok & ~passes
        improvement = missed & passes
        if damage:
            # Move one proposed failure test to the front. When it passes,
            # charge its cost only if it would otherwise follow the first loss.
            early = (1 << hints[move]) if hints is not None else 0
            if early & damage:
                price = 1
            elif damage & weak:
                fail = first(damage & weak, down)
                price = bool(early) + prefix(weak & ~early, fail, down)
            else:
                fail = first(damage, down)
                price = (
                    bool(early) + (weak & ~early).bit_count() + prefix(strong & ~early, fail, down)
                )
            spent += price
        elif improvement:
            hit = first(improvement, down)
            spent += ok.bit_count() + prefix(missed, hit, down)
            if spent <= 128:
                return spent, tried, move, hit
        else:
            spent += 128
        if spent >= 128:
            return 128, tried, -1, -1
    return spent, tried, -1, -1


def compare(a, b):
    common = gained = lost = moved = 0
    for left, right in zip(a, b, strict=True):
        x, y = left[2] >= 0, right[2] >= 0
        common += x and y
        gained += y and not x
        lost += x and not y
        moved += x and y and left[2] != right[2]
    return dict(
        common=common,
        gained=gained,
        lost=lost,
        net=gained - lost,
        neither=len(a) - common - gained - lost,
        changed_solution=moved,
        extra_calls=sum(y[0] - x[0] for x, y in zip(a, b, strict=True)),
        extra_attempts=sum(y[1] - x[1] for x, y in zip(a, b, strict=True)),
    )


def entry(data, screens, moves=None, checks=None, *, reverse=False, backwards=False):
    info, records = f.contest(data, moves, checks, reverse=reverse, backwards=backwards)
    for i, panel in enumerate(screens):
        act = None if moves is None else moves[i]
        hint = None if checks is None else checks[i]
        if records[i] != whole(panel, act, hint, reverse):
            raise ValueError(f"Different cost, decision or witness at {i}")
    if len(records) != len(screens):
        raise ValueError("Missing draft")
    return info, records


def replies(plan, data, score):
    loaded = {k: grades.archive.open_record(k, h) for k, h in score["predictions"].items()}
    events = runpy.run_path("examples/benchmark/events.py")
    result = {}
    for event, field in [(plan["design"], "move"), (plan["test"], "checks")]:
        rows = events["packet"](event)[2]
        answers = grades.series(event.replace("-", "_"), rows, loaded)
        if set(answers) != set(plan["policies"]):
            raise ValueError("Different player list")
        for name, blob in answers.items():
            record = score["events"][event]["players"][name]
            if record["sha256"] != digest(blob) or record["grade"]["invalid"]:
                raise ValueError("Inconsistent submission")
            item = result.setdefault(name, {})
            item[field] = f.proposals(data, blob, field)
            item[field + "_sha256"] = digest(blob)
            if field == "move":
                item["strict"] = record["grade"]["strict"]
            else:
                item["caught"] = record["grade"]["caught"]
    return result


def evaluate(receipt, backwards=False, quiet=True):
    plan = settings()
    score = json.loads(checked(grades.SCORE, receipt))
    data = f.game.load()
    screens = panels(data)
    responses = replies(plan, data, score)
    schedules = {}
    archive = {}
    names = plan["policies"]
    if backwards:
        names = names[::-1]
    for label in plan["orders"]:
        rev = label == "decreasing"
        common, baseline = entry(data, screens, reverse=rev, backwards=backwards)
        if not rev and (common["verified"], common["calls"]) != (88, 260998):
            raise ValueError("Callback result mismatch")
        records = archive[label] = {"neither": baseline}
        members = {}
        for name in names:
            r = responses[name]
            moves, checks = r["move"], r["checks"]
            total = sum(
                not (after[j] >> s & 1)
                for (_, _, after), h in zip(screens, checks, strict=True)
                for j, s in enumerate(h)
            )
            if total != r["caught"]:
                raise ValueError("Inspect Test count mismatch")
            summary = {}
            results = records[name] = {}
            for tag, a, b in [
                ("designer", moves, None),
                ("tester", None, checks),
                ("both", moves, checks),
            ]:
                item, rows = entry(data, screens, a, b, reverse=rev, backwards=backwards)
                want = r["strict"] if a is not None else common["first"]
                if item["first"] != want:
                    raise ValueError("Inspect Design count mismatch")
                summary[tag] = item
                results[tag] = rows
            effect = compare(results["designer"], results["both"])
            if effect["changed_solution"]:
                raise ValueError("First successful edit cannot change with a test priority")
            members[name] = dict(
                **summary,
                hint_effect=effect,
                designer_effect=compare(results["tester"], results["both"]),
                joint_effect=compare(baseline, results["both"]),
            )
            if not quiet:
                print(
                    label,
                    name,
                    "verified",
                    summary["both"]["verified"],
                    "net",
                    effect["net"],
                    flush=True,
                )
        schedules[label] = dict(neither=common, players=members)
    raw = encode(archive)
    main = schedules["increasing"]["players"][plan["main"]]
    inputs = {
        k: {n: h for n, h in v.items() if n not in ("move", "checks")} for k, v in responses.items()
    }
    report = dict(
        study=plan["study"],
        protocol=RULE,
        source=receipt,
        code=digest(Path(__file__).read_bytes()),
        actor=digest(Path(f.__file__).read_bytes()),
        primary=main["hint_effect"],
        success=main["hint_effect"]["net"] > 0,
        inputs=inputs,
        schedules=schedules,
        archive=digest(raw),
    )
    return report, raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("record", "verify"))
    p.add_argument("--grades", required=True, help="SHA-256 of reports/direct-events.json")
    args = p.parse_args()
    new = args.step == "record"
    if any(x.is_symlink() or x.exists() == new for x in (RAW, OUT)):
        p.error("Use two fresh paths for record or two existing files for verify")
    report, raw = evaluate(args.grades, not new, False)
    encoded = encode(report)
    if new:
        with RAW.open("xb") as stream:
            stream.write(gzip.compress(raw, compresslevel=6, mtime=0))
        with OUT.open("xb") as stream:
            stream.write(encoded)
    if f.game.limited(OUT, 400_000) != encoded or RAW.stat().st_size > 8_000_000:
        p.error("Inconsistent records")
    with gzip.open(RAW, "rb") as stream:
        if stream.read(len(raw) + 1) != raw:
            p.error("Different draft-level decisions")
    print("primary", report["primary"], digest(encoded), flush=True)


if __name__ == "__main__":
    main()
