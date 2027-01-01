"""Run one of nine AtomBench extensions with the same model adapter.

One JSON request on stdout, one JSON reply on stdin. Use a fresh model context
for each question. No official outcomes are needed to export, collect or audit
an attempt. Only an explicit score request opens the answers.
"""

from __future__ import annotations

import argparse
import json
import math
import runpy
import sys
import time
from collections import namedtuple
from datetime import UTC, datetime
from pathlib import Path

from atombench import files, runner, transfer
from atompile.practice import parse

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
FORMAT = "atombench-extensions-1"
Event = namedtuple("Event", "script role field prompts")
EVENTS = {
    "preserve": Event("preserve_play", "designer", "move", 2048),
    "inspect-design": Event("inspect_launches", "designer", "move", 2048),
    "inspect-test": Event("inspect_launches", "tester", "checks", 2048),
    "sign-forecast": Event("predict_signs", "forecaster", "probabilities", 784),
    "sign-inspect": Event("predict_signs", "inspector", "weights", 784),
    "support-repair": Event("restore_support", "repair", "choice", 640),
    "support-load": Event("restore_support", "challenge", "axes", 640),
    "torque-bid": Event("torque_bids", "direct", "torque_pN_nm", 4),
    "torque-forecast": Event("torque_bids", "forecast", "probabilities", 28),
}
FIELDS = {
    "move": "One integer edit index from 0 to 47",
    "checks": "48 start IDs from 0 to 127, one per edit",
    "probabilities": "Eight probabilities from 0 to 1 in the given order",
    "weights": "Eight nonnegative weights summing to 1 in the given order",
    "choice": "One letter A through D, or four probabilities in that order",
    "axes": "Four diameter numbers from 0 to 3, or four probability vectors in A through D order",
    "torque_pN_nm": "An integer from the listed levels, or 0 to abstain",
}
GRADES = {
    "preserve_play": None,
    "inspect_launches": "result",
    "predict_signs": "eight-signs",
    "restore_support": "paired-supports",
    "torque_bids": "torque-bids",
}


def module(event):
    """Task names only select local, checked-in examples."""
    e = EVENTS[event]
    return runpy.run_path(str(HOME / (e.script + ".py")))


def questions(e, lib):
    """Use the original, unmodified prompt text and original order."""
    if e.script == "preserve_play":
        rows = lib["prepare"](lib["observations"]())
    elif e.script == "inspect_launches":
        rows = lib["questions"](e.role, lib["inputs"]())
    else:
        args = lib["inputs"]()
        if e.script != "predict_signs":
            args = (args,)
        raw = lib["export"](e.role, *args)["questions.jsonl"]
        rows = [parse(line) for line in raw.splitlines()]
    if (
        len(rows) != e.prompts
        or any(
            type(x) is not dict
            or set(x) != {"id", "prompt"}
            or not all(type(v) is str and v for v in x.values())
            for x in rows
        )
        or len({x["id"] for x in rows}) != e.prompts
    ):
        raise ValueError("Missing or duplicate prompts")
    return rows


def ready(e, lib):
    name = GRADES[e.script]
    return name is None or name in lib["PINS"]


def score(e, lib, raw):
    """Each event retains its own grouping, valid denominator and invalid penalties."""
    if not ready(e, lib):
        raise ValueError("Answers pending. Keep the completed run for later scoring.")
    grade = lib["score"]
    if e.script == "preserve_play":
        starts = lib["observations"]()
        return grade(starts, lib["answer_key"](starts), raw)
    cases = lib["inputs"]()
    if e.script == "inspect_launches":
        return grade(e.role, cases, lib["answers"](cases), raw)
    if e.script == "predict_signs":
        y, policies, _ = lib["answers"](cases[1])
        opponent = policies["forecaster"]["league"] if e.role == "inspector" else None
        return grade(e.role, raw, y, opponent)
    if e.script == "restore_support":
        return grade(e.role, raw, cases, lib["truth"](cases, lib["read"]("paired-supports")))
    return grade(e.role, raw, lib["truth"](lib["read"]("tested-torque")))


def result_spec(e):
    return dict(
        field=e.field, type=FIELDS[e.field], id="Supplied automatically. If included it must match."
    )


def binding(event, e, rows):
    packet = transfer.lines(rows)
    return dict(
        event=event,
        role=e.role,
        reply=result_spec(e),
        attempts=e.prompts,
        bytes=len(packet),
        sha256=files.digest(packet),
    )


def describe():
    events = {k: binding(k, e, questions(e, module(k))) for k, e in EVENTS.items()}
    return dict(format=FORMAT, attempts=sum(x["attempts"] for x in events.values()), events=events)


PIN = "dcaebea4f6718693ca6d6e9d8ae41ee6f7a3f94f77ba311d0a9dfc8a18304577"
INDEX = ROOT / "reports" / "extension-questions.json"
MAX_ROW = 2048
PAYLOAD = ("answers.jsonl", "timing.jsonl")


def manifest(path=INDEX):
    raw = files.response(path)
    if files.digest(raw) != PIN:
        raise ValueError("Use the published extension question list")
    return parse(raw)


def packet(name):
    e = EVENTS[name]
    lib = module(name)
    rows = questions(e, lib)
    packet = binding(name, e, rows)
    if packet != manifest()["events"][name]:
        raise ValueError("Question order, role or format changed")
    return e, lib, rows, packet


def request(q, e):
    return dict(**q, reply=result_spec(e))


def normalize(reply, q, e, lib):
    """Assign IDs on the host. Do not copy invalid text into the submission."""
    key = e.field
    bad = dict(id=q["id"], **{key: None})
    if (
        type(reply) is not dict
        or set(reply) not in ({key}, {key, "id"})
        or reply.get("id", q["id"]) != q["id"]
    ):
        return bad
    value = reply[key]
    if key == "move":
        good = type(value) is int and 0 <= value < 48
    elif key == "checks":
        good = type(value) is list and len(value) == 48
        if good:
            # Do not lose 47 legal inspections because of one malformed or illegal start.
            value = [v if type(v) is int and 0 <= v < 128 else None for v in value]
    else:
        good = lib["valid"](e.role, value)
    row = {"id": q["id"], key: value} if good else bad
    return row if len(files.encode(row)) + 1 <= MAX_ROW else bad


def receive(msg):
    """The model driver owns networking, model access and any associated costs."""
    sys.stdout.buffer.write(files.encode(msg) + b"\n")
    sys.stdout.buffer.flush()
    line = sys.stdin.buffer.readline(4097)
    if not line:
        raise ValueError("Adapter closed early. No completion receipt was issued.")
    if len(line) > 4096 or not line.endswith(b"\n"):
        raise ValueError("Use one complete reply per line, at most 4096 bytes")
    try:
        return parse(line)
    except (ValueError, TypeError, RecursionError, UnicodeError):
        return None


def receipt(packet, info, started, ended, hashes):
    return dict(
        format=FORMAT,
        index=PIN,
        questions=packet,
        settings=info,
        started_utc=started,
        ended_utc=ended,
        attempts_per_prompt=1,
        feedback=False,
        files=hashes,
    )


def note(q, answer, duration):
    return dict(
        id=q["id"],
        elapsed_ns=duration,
        prompt=files.digest(q["prompt"].encode()),
        answer=files.digest(answer),
    )


def collect(name, folder, reply, metadata):
    """Call reply(request) exactly once per presentation. Never ask for an answer key."""
    info = parse(files.encode(runner.settings(metadata)))
    e, lib, rows, details = packet(name)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    start = datetime.now(UTC).isoformat()
    with (folder / PAYLOAD[0]).open("xb") as answers, (folder / PAYLOAD[1]).open("xb") as times:
        for q in rows:
            msg = request(q, e)
            t0 = time.perf_counter_ns()
            response = reply(msg)
            elapsed = time.perf_counter_ns() - t0
            row = files.encode(normalize(response, q, e, lib)) + b"\n"
            answers.write(row)
            answers.flush()
            times.write(files.encode(note(q, row, elapsed)) + b"\n")
            times.flush()
    hashes = {k: files.digest(files.response(folder / k)) for k in PAYLOAD}
    record = receipt(details, info, start, datetime.now(UTC).isoformat(), hashes)
    with (folder / "run.json").open("xb") as f:
        f.write(files.encode(record) + b"\n")
    return record


def inspect(folder, *, grade=False):
    """Verify before grading. A local hash is not an independent timestamp."""
    folder = Path(folder)
    rec = parse(files.response(folder / "run.json"))
    if type(rec) is not dict or type(rec.get("questions")) is not dict:
        raise ValueError("Expected a run receipt")
    name = rec["questions"].get("event")
    if type(name) is not str or name not in EVENTS:
        raise ValueError("Unrecognized event")
    e, lib, rows, details = packet(name)
    info = runner.settings(rec.get("settings"))
    start, stop = rec.get("started_utc"), rec.get("ended_utc")
    if not all(
        type(t) is str and t.endswith("+00:00") and datetime.fromisoformat(t).tzinfo == UTC
        for t in (start, stop)
    ) or datetime.fromisoformat(stop) < datetime.fromisoformat(start):
        raise ValueError("Expected ordered UTC timestamps")
    raw, log = (files.response(folder / k) for k in PAYLOAD)
    hashes = {k: files.digest(v) for k, v in zip(PAYLOAD, (raw, log), strict=True)}
    if files.encode(rec) != files.encode(receipt(details, info, start, stop, hashes)):
        raise ValueError("Different questions, answers or timing log")
    times = []
    missing = 0
    for q, answer, line in zip(
        rows, raw.splitlines(keepends=True), log.splitlines(keepends=True), strict=True
    ):
        row = parse(answer)
        entry = parse(line)
        elapsed = entry.get("elapsed_ns") if type(entry) is dict else None
        if (
            type(elapsed) is not int
            or not 0 <= elapsed < 2**63
            or line != files.encode(note(q, answer, elapsed)) + b"\n"
            or type(row) is not dict
            or set(row) != {"id", e.field}
            or answer != files.encode(normalize(row, q, e, lib)) + b"\n"
        ):
            raise ValueError("Malformed or reordered run")
        missing += row[e.field] is None
        times.append(elapsed / 1e6)
    times.sort()
    n = len(times)
    out = dict(
        run=rec,
        attempts=n,
        empty_or_malformed=missing,
        elapsed_ms=dict(
            total=math.fsum(times),
            median=(times[(n - 1) // 2] + times[n // 2]) / 2,
            p95=times[math.ceil(n * 0.95) - 1],
        ),
        grade_available=ready(e, lib),
    )
    if grade:
        out["result"] = score(e, lib, raw)
    return out


EXAMPLE = dict(
    runner.EXAMPLE,
    model="abstain",
    decoding="always bid 0",
    prompt_format="original question with JSON field description",
    cost_usd=0,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("settings")
    sub.add_parser("verify")
    for command in ("show", "export", "run"):
        task = sub.add_parser(command)
        task.add_argument("event", choices=list(EVENTS))
        if command == "show":
            task.add_argument("index", type=int)
        else:
            task.add_argument("folder", type=Path)
        if command == "run":
            task.add_argument("--settings", type=Path, required=True)
    for command in ("inspect", "score"):
        sub.add_parser(command).add_argument("folder", type=Path)
    a = parser.parse_args(argv)
    try:
        if a.cmd == "settings":
            result = EXAMPLE
        elif a.cmd == "list":
            result = {
                k: dict(
                    role=e.role,
                    field=e.field,
                    prompts=e.prompts,
                    grade_available=ready(e, module(k)),
                )
                for k, e in EVENTS.items()
            }
        elif a.cmd == "verify":
            rec = describe()
            if rec != manifest():
                raise ValueError("Prompt packet differs from published questions")
            result = dict(events=len(EVENTS), attempts=rec["attempts"], index=PIN)
        elif a.cmd == "run":
            metadata = parse(files.response(a.settings))
            result = collect(a.event, a.folder, receive, metadata)
        elif a.cmd in ("inspect", "score"):
            result = inspect(a.folder, grade=a.cmd == "score")
        else:
            e, _, rows, details = packet(a.event)
            if a.cmd == "show":
                if not 0 <= a.index < len(rows):
                    raise ValueError("Question index out of range")
                result = request(rows[a.index], e)
            else:
                result = files.write_new(
                    a.folder,
                    {
                        "questions.jsonl": transfer.lines(rows),
                        "event.json": files.encode(details) + b"\n",
                        "Diamond_Machine_Parts.LICENSE": (ROOT / files.CREDIT).read_bytes(),
                    },
                )
    except (ValueError, TypeError, OSError, RecursionError, OverflowError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(result, indent=2, allow_nan=False),
        file=sys.stderr if a.cmd == "run" else sys.stdout,
    )


if __name__ == "__main__":
    main()
