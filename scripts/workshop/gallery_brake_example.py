"""Build a local copy of the GPT-OSS example and its five-brake measurements for the gallery."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from atompile import play_brakes as g

REPORT = "d5ce929466477abfbd661d9dd3cf30333f97fe7b8a4d132552827166d595f14e"
TARGET = Path("site/brake-example-data.js")


def payload():
    answer = g.d.read(g.PREDICTION, g.SAMPLE, 8192)
    report = g.replay(g.d.read(g.EXAMPLE, REPORT, g.LIMIT))
    if g.from_player(answer) != report["proposal"] or not report["fine"]:
        raise ValueError(
            "The saved model vote and the physics report must cover exactly the same drawing"
        )
    data = g.d.encode(dict(answer=answer, report=report))
    if len(data) > g.LIMIT + 8192:
        raise ValueError("Unexpected gallery size")
    return b"window.brakeExample=" + data + b";\n"


def build(target=TARGET, *, verify=False):
    binary = payload()
    if not verify:
        with target.open("xb") as out:
            out.write(binary)
    if target.is_symlink() or target.stat().st_size != len(binary) or target.read_bytes() != binary:
        raise ValueError("Different brake example data")
    return hashlib.sha256(binary).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args(argv)
    print(build(verify=options.verify), TARGET)


if __name__ == "__main__":
    main()
