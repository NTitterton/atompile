"""Export the blind traces and both grades for the offline Eight Moves viewer.

Run with python -m scripts.workshop.gallery_eight_moves in the source checkout.
The motion reports and raw scores remain the authorities on the public branch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from atompile import eight_results as g
from atompile.fetch import digest
from examples.benchmark import eight_moves as demo

f, e, d = g.f, g.e, g.d
OUT = Path("site/eight-records.js")
NOTE = Path("reports/gallery-eight-moves.json")
PREFIX = b"window.eightRecords="
LIMIT = 1_250_000


def pack(rows, actions, coarse, fine, blocked):
    """Preserve integer credits. Store the 128 common starts in hexadecimal."""
    if len(rows) != 120 or set(actions) != set(e.PLAYERS):
        raise ValueError("All designers and drawings required")
    origins = [row["initial"] for row in rows]
    paths = e.paths(origins, actions)
    encoded = {}
    for arm in e.PLAYERS:
        codes = [list(seq) for seq in zip(*actions[arm], strict=True)]
        encoded[arm] = ["".join(x) for x in codes]
        for i, seq in enumerate(codes):
            if [demo.frame(rows[i], seq[:j]) for j in range(9)] != [path[i] for path in paths[arm]]:
                raise ValueError("Different incremental gear")
    grades = {}
    for mode, ratings in (("coarse", coarse), ("fine", fine)):
        expected = set(f.requested(paths, origins, mode))
        if (
            expected != set(ratings) | set(blocked[mode])
            or set(ratings) & set(blocked[mode])
            or not set(origins) <= set(ratings)
            or d.REFERENCE not in ratings
        ):
            raise ValueError("Different scoring inventory")
        cap = g.COARSE if mode == "coarse" else g.JOINT
        slots = {}
        for w, value in ratings.items():
            mask = value["mask"]
            n = value["robust"]
            credit = value["credit"]
            if (
                type(mask) is not str
                or len(mask) != 32
                or f"{int(mask, 16):032x}" != mask
                or int(mask, 16).bit_count() != n
                or type(n) is not int
                or type(credit) is not int
                or not 0 <= credit <= cap * n // 128
                or value["score"] != credit / cap
            ):
                raise ValueError("Malformed energy or launch count")
            slots[w] = [credit, n if mode == "coarse" else mask]
        for w in blocked[mode]:
            slots[w] = None
        grades[mode] = slots
    if any((grades["coarse"][w] is None) != (v is None) for w, v in grades["fine"].items()):
        raise ValueError("Balance flag changed between resolutions")
    return dict(version=1, initial=origins, actions=encoded, **grades)


def bundle(result):
    choices = result["choices"]
    doc, origins = f.votes.locked(choices, deep=True)
    rows = demo.drawings()
    if origins != [x["initial"] for x in rows]:
        raise ValueError("Changed inputs")
    invalid = {}
    scores = {}
    for mode in ("coarse", "fine"):
        archived, values = f.read(mode, result[mode + "_report"], choices, doc, origins)
        invalid[mode] = archived["layout"]["invalid"]
        scores[mode] = g.measure(mode, values)
    out = pack(rows, doc["actions"], scores["coarse"], scores["fine"], invalid)
    out["main"] = {
        k: result["contrasts"]["local"][k]
        for k in ("wins", "ties", "losses", "integer_limits", "credit")
    }
    out["main"]["success"] = result["success"]
    out["totals"] = {
        k: [r["credit"], r["robust"], r["distinct"], r["invalid"]]
        for k, r in result["terminal"].items()
    }
    out["nominees"] = {
        k: (r["indices"] if r is not None else []) for k, r in result["nominations"].items()
    }
    return out


def build(pin):
    if not d.fingerprint(pin) or digest(e.RESULTS) != pin:
        raise ValueError("Supply the frozen Eight Moves result digest")
    report = g.locked(pin, deep=True)
    files = (
        e.PLAN,
        e.ANSWERS,
        e.TAPE,
        e.COARSE,
        d.archive(e.COARSE),
        e.FINE,
        d.archive(e.FINE),
        e.RESULTS,
        Path(demo.__file__).resolve().relative_to(Path.cwd()),
        Path("site/blanks.js"),
        Path("site/eight-frames.js"),
        Path("site/carve.js"),
        Path("site/tooth-camera.js"),
    )
    if any(a.is_symlink() or not a.is_file() for a in files):
        raise ValueError("Missing gallery data or code")
    obj = bundle(report)
    obj["result"] = pin
    payload = PREFIX + d.encode(obj) + b";\n"
    if len(payload) > LIMIT or b"<" in payload:
        raise ValueError("Oversized or unsafe viewer payload")
    record = dict(
        version=1,
        sources={str(v): digest(v) for v in files},
        program=digest(Path(__file__)),
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
        moves=report["decisions"],
        calls=report["calls"],
        totals=obj["totals"],
        main=obj["main"],
        nominees=obj["nominees"],
    )
    return payload, d.encode(record) + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    payload, note = build(a.result)
    for path, content in ((OUT, payload), (NOTE, note)):
        if path.is_symlink() or path.exists() != a.verify:
            raise ValueError("Create a fresh export or verify the two existing files")
        if a.verify:
            if digest(path) != hashlib.sha256(content).hexdigest():
                raise ValueError("Changed export")
        else:
            with path.open("xb") as stream:
                stream.write(content)
    print(len(payload), hashlib.sha256(payload).hexdigest(), json.loads(note)["main"])


if __name__ == "__main__":
    main()
