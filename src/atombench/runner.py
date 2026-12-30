"""Evaluate a model one prompt at a time. No network library or model runtime required."""

from __future__ import annotations

import math
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from atompile.practice import field, parse

from . import __version__, files, practice

# Explicit fields keep incidental settings and provider credentials out of the log.
TEXT_FIELDS = ("model", "revision", "adapter", "hardware", "decoding", "prompt_format")
RUN_FORMAT = "atombench-practice-run-1"
LIMIT = 4096
EXAMPLE = {
    "model": "fixed-letter",
    "revision": "1",
    "adapter": "none",
    "hardware": "CPU",
    "decoding": "always A",
    "prompt_format": "prompt only",
    "batch_size": 1,
    "cost_usd": 0.0,
}


def settings(value):
    """Run cost is supplied by the operator and can be unknown."""
    if not isinstance(value, dict) or set(value) != {*TEXT_FIELDS, "batch_size", "cost_usd"}:
        raise ValueError("Use exactly the fields in 'atombench settings'")
    if any(
        not isinstance(value[k], str)
        or not value[k].strip()
        or len(value[k]) > 512
        or not value[k].isprintable()
        for k in TEXT_FIELDS
    ):
        raise ValueError("Use nonempty, single-line descriptions up to 512 characters")
    if type(value["batch_size"]) is not int or value["batch_size"] != 1:
        raise ValueError("The runner uses batch size one")
    cost = value["cost_usd"]
    if cost is not None and (
        type(cost) not in (float, int) or not 0 <= cost <= 1e12 or not math.isfinite(cost)
    ):
        raise ValueError("Give a nonnegative dollar cost or null")
    return value


def normalize(reply, q):
    """Reject extra information, including attempts to change the question ID."""
    invalid = {"id": q["id"], "answer": None}
    if not isinstance(reply, dict) or "id" in reply:
        return invalid
    value = {"id": q["id"], **reply}
    if field(value, q["event"] == "forecast") is None:
        return invalid
    return value


def line_reply(prompt):
    """Send one request on stdout. The parent process supplies one reply on stdin."""
    sys.stdout.buffer.write(files.encode({"prompt": prompt}) + b"\n")
    sys.stdout.buffer.flush()
    line = sys.stdin.buffer.readline(LIMIT + 1)
    if not line:
        raise ValueError(
            "Adapter closed before the last prompt. The unfinished files are ungraded."
        )
    if len(line) > LIMIT or not line.endswith(b"\n"):
        raise ValueError("Expected one newline-terminated JSON reply of at most 4096 bytes")
    try:
        return parse(line)
    except (TypeError, ValueError, RecursionError, UnicodeDecodeError):
        return None


def _stamp():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _mark(q, row, elapsed):
    return dict(
        id=q["id"],
        view=q.get("view", "original"),
        prompt_sha256=files.digest(q["prompt"].encode()),
        answer_sha256=files.digest(row),
        elapsed_ns=elapsed,
    )


class _Practice:
    name = practice.NAME
    packet = practice.grade.RECEIPT
    answers = practice.ANSWERS
    format = RUN_FORMAT
    questions = staticmethod(practice.questions)
    normalize = staticmethod(normalize)
    score = staticmethod(practice.score)


def _protocol(name):
    if name == practice.NAME:
        return _Practice()
    from .edits import track

    return track(name)


def _receipt(info, started, ended, payload, protocol):
    return dict(
        format=protocol.format,
        atombench=__version__,
        track=protocol.name,
        packet=protocol.packet,
        settings=info,
        started_utc=started,
        ended_utc=ended,
        attempts_per_prompt=1,
        feedback=False,
        files=payload,
    )


def collect(directory, reply, metadata, *, track=practice.NAME):
    """Call reply(prompt) exactly once per question, without reading the answer key.

    Use a fresh directory. For practice, return a dict with 'answer' and,
    for a forecast only, optionally 'probability'. For interiors or launch
    return a dict with one 'move' integer. No retries or corrections.
    An interrupt leaves an incomplete run and no completion receipt.
    """
    protocol = _protocol(track)
    info = parse(files.encode(settings(metadata)))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = _stamp()
    with (directory / "timing.jsonl").open("xb") as log:
        for view, name in protocol.answers.items():
            with (directory / name).open("xb") as answers:
                for q in protocol.questions(view):
                    t0 = time.perf_counter_ns()
                    response = reply(q["prompt"])
                    elapsed = time.perf_counter_ns() - t0
                    row = files.encode(protocol.normalize(response, q)) + b"\n"
                    answers.write(row)
                    answers.flush()
                    log.write(files.encode(_mark(q, row, elapsed)) + b"\n")
                    log.flush()
    payload = {
        k: files.digest(files.response(directory / k))
        for k in (*protocol.answers.values(), "timing.jsonl")
    }
    receipt = _receipt(info, started, _stamp(), payload, protocol)
    with (directory / "run.json").open("xb") as f:
        f.write(files.encode(receipt) + b"\n")
    return receipt


def inspect(directory, *, track=practice.NAME):
    """Check local consistency and report observed latencies, including driver overhead."""
    directory = Path(directory)
    protocol = _protocol(track)
    receipt = parse(files.response(directory / "run.json"))
    if not isinstance(receipt, dict):
        raise ValueError("Malformed run receipt")
    payload = {
        k: files.response(directory / k) for k in (*protocol.answers.values(), "timing.jsonl")
    }
    hashes = {k: files.digest(raw) for k, raw in payload.items()}
    info = settings(receipt.get("settings"))
    start = receipt.get("started_utc")
    stop = receipt.get("ended_utc")
    if not all(
        isinstance(t, str) and t.endswith("+00:00") and datetime.fromisoformat(t).tzinfo == UTC
        for t in (start, stop)
    ):
        raise ValueError("Expected UTC run times")
    if files.encode(receipt) != files.encode(_receipt(info, start, stop, hashes, protocol)):
        raise ValueError("Different answers, timing or protocol")
    marks = iter(payload["timing.jsonl"].splitlines())
    durations = []
    counts = Counter()
    for view, name in protocol.answers.items():
        for q, row in zip(
            protocol.questions(view), payload[name].splitlines(keepends=True), strict=True
        ):
            mark = parse(next(marks, b"null"))
            elapsed = mark.get("elapsed_ns") if isinstance(mark, dict) else None
            if (
                type(elapsed) is not int
                or not 0 <= elapsed < 2**63
                or mark != _mark(q, row, elapsed)
            ):
                raise ValueError("Unexpected prompt, answer, timing or presentation order")
            answer = parse(row)
            if not isinstance(answer, dict) or answer.get("id") != q["id"]:
                raise ValueError("Answer ID mismatch")
            answer.pop("id")
            if files.encode(protocol.normalize(answer, q)) + b"\n" != row:
                raise ValueError("Malformed answer record")
            durations.append(elapsed / 1e6)
            counts[view] += 1
    if next(marks, None) is not None:
        raise ValueError("Extra timing entries")
    durations.sort()
    return dict(
        run=receipt,
        attempts=dict(counts),
        elapsed_ms=dict(
            total=math.fsum(durations),
            median=(durations[(len(durations) - 1) // 2] + durations[len(durations) // 2]) / 2,
            p95=durations[math.ceil(0.95 * len(durations)) - 1],
        ),
        scores=protocol.score(*(payload[name] for name in protocol.answers.values())),
    )
