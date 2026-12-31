"""Build the offline AtomBench six-order score explorer from the published calls."""

from __future__ import annotations

import argparse
import base64
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from atompile import six_orders as m

if __package__:
    from . import practice_review as review
else:
    import practice_review as review

PIN = "8a17eb31fb5ef6b505a424502f7c621547d666c1cd391d8549e199c3fca3afd8"
RESULT = "a32ce8c585791afed34c03bf2860c569443ee862b7266c88055d59752d5a94ca"
REPORT = Path("reports/six-orders-atlas.json")
PAGE = m.first.HOME / "six-orders.html"
TEMPLATE = Path(__file__).with_suffix(".html")
PACK = struct.Struct("<6f")
MARK = b"__ATOMBENCH_ORDERS__"


def pack(values):
    """Keep all raw letter logits, with no rounding for the browser."""
    raw = bytearray()
    for row in values:
        m.first.choose(row)
        raw.extend(PACK.pack(*row))
    if len(raw) != PACK.size * m.K * m.N:
        raise ValueError("Missing presentations")
    return base64.b64encode(raw).decode("ascii")


def panel(items, rows):
    prompts = {(row["view"], row["id"]): row for row in m.first.questions()}
    questions = []
    for j, q in enumerate(items):
        entry = review.question(q, prompts)
        if any(
            row["id"] != q["id"]
            or row["event"] != q["event"]
            or review.split(row)
            != dict(
                head=entry["head"],
                tail=entry["tail"],
                options=entry["options"][i:] + entry["options"][:i],
            )
            for i, row in enumerate(rows[j :: m.N])
        ):
            raise ValueError("A presentation changed a question or option")
        questions.append({k: v for k, v in entry.items() if k not in ("missing", "action")})
    if len(questions) != m.N or len(rows) != m.N * m.K:
        raise ValueError("Incomplete question set")
    return questions


def record(items, rows, player, values, official):
    summary, _ = m.read_player(items, rows, player, values)
    if summary != official:
        raise ValueError("Original judgments or event totals differ from the published record")
    totals = {k: [*v["by_order"], v["pooled"]] for k, v in summary["events"].items()}
    forecast = summary["forecast"]
    calls = [*forecast["individual"], forecast["pooled"]]
    labels = ("balanced_accuracy", "brier", "pass_recall", "failure_recall")
    scores = {k: [q[k] for q in calls] for k in labels}
    return dict(
        id=player,
        events=totals,
        forecast=scores,
        raw=pack(values),
        submission=summary["submission"],
    )


def inputs():
    raw = m.OUT.read_bytes()
    if m.first.sha(raw) != RESULT:
        raise ValueError("Different six-order grades")
    doc = m.s.parse(raw)
    cfg = m.config()
    rows, scores = m.load(PIN)
    if (
        doc["record"] != PIN
        or doc["rule"] != m.PIN
        or doc["key"] != cfg["sources"][str(m.before.KEY)]
        or set(doc["players"]) != set(m.first.POLICIES)
    ):
        raise ValueError("Different player list or question key")
    items = m.s.load(m.before.KEY, doc["key"])
    return dict(
        items=panel(items, rows),
        models=[
            record(items, rows, name, scores["scores"][name], doc["players"][name])
            for name in m.first.POLICIES
        ],
        record=PIN,
        grades=RESULT,
        key=doc["key"],
    )


def render(data, template):
    if template.count(MARK) != 1:
        raise ValueError("Expected one data block")
    return template.replace(MARK, m.first.encode(data).replace(b"<", b"\\u003c"))


def build():
    data = inputs()
    template = TEMPLATE.read_bytes()
    page = render(data, template)
    return page, dict(
        record=PIN,
        grades=RESULT,
        key=data["key"],
        questions=len(data["items"]),
        players=len(data["models"]),
        decisions=m.K * m.N * len(data["models"]),
        logits=m.K**2 * m.N * len(data["models"]),
        template=m.first.sha(template),
        builder=m.first.sha(Path(__file__).read_bytes()),
        review=m.first.sha(review.TEMPLATE.with_suffix(".py").read_bytes()),
        bytes=len(page),
        sha256=m.first.sha(page),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Write a fresh HTML file")
    parser.add_argument("--report", type=Path, help="Write its receipt to a fresh JSON file")
    args = parser.parse_args()
    if bool(args.write) != bool(args.report):
        parser.error("Use --write and --report together")
    page, info = build()
    receipt = m.first.encode(info) + b"\n"
    if args.write:
        if args.write.resolve() == args.report.resolve() or any(
            path.is_symlink() or path.exists() for path in (args.write, args.report)
        ):
            parser.error("Use two different new files")
        for output, body in ((args.write, page), (args.report, receipt)):
            with output.open("xb") as f:
                f.write(body)
    elif page != PAGE.read_bytes() or receipt != REPORT.read_bytes():
        raise ValueError("Score explorer or receipt changed")
    print(info["sha256"], info["bytes"], info["logits"])


if __name__ == "__main__":
    main()
