"""Build the offline practice form from only the two public question lists."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from atompile import practice_scores as packet

TEMPLATE = Path(__file__).with_suffix(".html")
PAGE = packet.HOME / "practice.html"


def build():
    rows = packet.questions()
    groups = {v: [r for r in rows if r["view"] == v] for v in packet.s.ORDERS}
    for view, batch in groups.items():
        expected = [
            f"{event}.{i:03d}"
            for event, n in packet.s.COUNT.items()
            if view == "original" or event != "forecast"
            for i in range(n)
        ]
        if [row["id"] for row in batch] != expected:
            raise ValueError("Unexpected question order")
        for row in batch:
            lines = row["prompt"].splitlines()
            start = next(i for i, text in enumerate(lines) if text.startswith("A "))
            if any(
                not lines[start + i].startswith(key + " ") for i, key in enumerate(packet.s.LETTERS)
            ):
                raise ValueError("The form requires six consecutive answers")
    data = packet.encode(dict(version=packet.s.RECEIPT, **groups)).replace(b"<", b"\\u003c")
    body = TEMPLATE.read_bytes()
    if body.count(b"__QUESTIONS__") != 1:
        raise ValueError("Wrong HTML template")
    return body.replace(b"__QUESTIONS__", data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", type=Path, help="Create a new offline form at this path")
    opts = p.parse_args()
    raw = build()
    if opts.write:
        with opts.write.open("xb") as target:
            target.write(raw)
    elif PAGE.read_bytes() != raw:
        p.error("Published form differs from the question packet and template")
    print(packet.sha(raw), len(raw))


if __name__ == "__main__":
    main()
