"""Package the rigid-wheel subset study for local replay in Six Teeth."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from atompile import restore_symmetry as study
from atompile.fetch import digest

d = study.d
OUT = Path("site/tooth-records.js")
NOTE = Path("reports/gallery-six-teeth.json")
PREFIX = b"window.toothRecords="
LIMIT = 500_000
ASSETS = tuple(
    Path("site", name)
    for name in (
        "blanks.js",
        "carve.js",
        "tooth-camera.js",
        "cut-credit.js",
        "brake-record.js",
        "tooth-effects.js",
    )
)
FILES = (study.CFG, study.PLAN, study.RESULT, study.RAW, *ASSETS)


def pack(plan, raw, results):
    """Preserve every per-brake bit and all three energies for surviving starts."""
    if (
        plan["protocol"] != study.PIN
        or sorted(raw) != plan["words"]
        or len(raw) != 69
        or plan["controls"][0] != study.REF
        or set(plan["groups"]) != set(study.ROLES)
        or any(plan["groups"][k] != study.family(w) for k, w in study.settings()["roles"].items())
    ):
        raise ValueError("Different oriented inventory")
    if d.encode(results) != d.encode(study.grade(plan, raw)):
        raise ValueError("Edited launch or attribution summary")
    return dict(
        version=1,
        protocol=study.PIN,
        drawings=raw,
        steps=study.STEPS,
        scores=results["scores"],
        separate=results["separate"],
        groups=results["groups"],
        decision=results["decision"],
    )


def build(pin):
    if not d.fingerprint(pin) or any(p.is_symlink() or not p.is_file() for p in FILES):
        raise ValueError("Supply the result digest from a complete checkout")
    report = study.replay(pin)
    plan = d.read(study.PLAN, report["plan"])
    raw = d.read(study.RAW, report["archive"], study.LIMIT, packed=True)
    result = report["results"]
    data = pack(plan, raw, result)
    data["result"] = pin
    payload = PREFIX + d.encode(data) + b";\n"
    if len(payload) > LIMIT or b"<" in payload:
        raise ValueError("Unexpected characters or size in the gallery payload")
    sources = {str(v): digest(v) for v in FILES}
    for field, path in (("plan", study.PLAN), ("archive", study.RAW), ("protocol", study.CFG)):
        if sources[str(path)] != report[field]:
            raise ValueError("Changed source material")
    if sources[str(study.RESULT)] != pin:
        raise ValueError("Changed study result")
    receipt = dict(
        version=1,
        sources=sources,
        program=digest(Path(__file__)),
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
        wheels=len(raw),
        groups={k: g["full"] for k, g in result["groups"].items()},
        launches=result["totals"]["launches"],
        distinct_new=plan["counts"]["fresh"],
        decision=result["decision"],
        orders=sum(g["paths"]["orders"] for g in result["groups"].values()),
    )
    return payload, d.encode(receipt) + b"\n"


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
    print(len(payload), hashlib.sha256(payload).hexdigest(), json.loads(note)["groups"])


if __name__ == "__main__":
    main()
