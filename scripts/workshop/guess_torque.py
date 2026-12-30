"""Build an offline torque-direction exercise from the 24 original heated starts."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from atompile import resources, rim_signals
from atompile import torque_reading as t
from atompile.fetch import digest

PAGE = Path("examples/benchmark/guess-torque.html")
RAW = Path("reports/warm-rim-samples.jsonl.gz")
PINS = {
    "warm-rim": "cb9adc117724e0adb5444f893b0936ce363cfe2aa6839f22ab23b92d37e53dcb",
    "torque-reading": "326c714c2da12990634a5efd582111663cdaf80d4818f5208ed80f8ed205c64f",
    "warm-rim-plan": "dc1d196b222d0490991cc05a0f20dcb9e5969944be21beafc484e064d3f1d730",
}
EDITION = "17b824acfe95ab1982a3f3bfe1aaf7d269aa5155d51dbff9a442be385a88e77d"


def dataset(folder=None):
    docs = {}
    for k, h in PINS.items():
        p = Path("reports") / (k + ".json")
        if p.is_symlink() or digest(p) != h:
            raise ValueError("Need published traces and observer scores")
        docs[k] = json.loads(p.read_bytes())
    main, guess, plan = (docs[k] for k in PINS)
    cfg_path = Path("configs/warm-rim.json")
    cfg = json.loads(cfg_path.read_bytes())
    if digest(cfg_path) != plan["config"]:
        raise ValueError("Different preparation rule")
    if folder is not None:
        db = rim_signals.evidence(folder, sha256=EDITION)
        saved, settings, cases = rim_signals.motions(db)
        if (cfg, plan) != (saved, settings):
            raise ValueError("Wrong thermal preparations")
    else:
        cases = t.origin.load_cases(RAW, main["samples"])
    rebuilt = t.report((cfg, plan, cases), main)
    if any(guess[k] != v for k, v in rebuilt.items()):
        raise ValueError("Different predictions")
    return stimuli(cfg, cases, rebuilt)


def stimuli(cfg, cases, report):
    result = []
    for group, verdict in zip(cases, report["rows"], strict=True):
        job = group["job"]
        if job["id"] != verdict["id"]:
            raise ValueError("Observer labels have moved")
        if job["step_fs"] != cfg["step_fs"] or not job["seed"]:
            continue
        curves = {}
        for label in t.origin.BRANCHES:
            arm = group["arms"][label]
            values = t.traces.observe(arm, cfg)
            if values.times_fs != t.TIMES or values.angles_mdeg[0] != 0:
                raise ValueError("Different sampling")
            late = t.signal(values, "tail")
            t.origin.close(late, t.origin.reading(arm, cfg))
            component = t.signal(values)
            for k, y in [("tail", late), (t.PRIMARY, component)]:
                if label in t.DIRECTIONS and y != verdict["scores"][k]["signal"][label]:
                    raise ValueError("Changed observation")
            curves[label] = dict(
                y=[round(y, 6) for y in values.angles_mdeg], late=late, fit=component
            )
        result.append(dict(gear=job["gear"], seed=job["seed"], curves=curves))
    if len(result) != 24 or {(r["gear"], r["seed"]) for r in result} != {
        (f["name"], s) for f in cfg["fixtures"] for s in cfg["seeds"]
    }:
        raise ValueError("One triplet per heated start")
    return dict(cases=result, manifest=EDITION, primary=PINS["warm-rim"])


def build(doc):
    template = Path(__file__).with_suffix(".html").read_text()
    blob = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if template.count("{{DATA}}") != 1 or template.count("{{NOTICE}}") != 1 or "<" in blob:
        raise ValueError("Unsafe rendering input")
    return (
        template.replace("{{DATA}}", blob)
        .replace("{{NOTICE}}", html.escape(resources.MOORE_NOTICE.read_text()))
        .encode()
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tables", type=Path, help="Verified Rim Signals folder")
    cli.add_argument("--out", type=Path, default=PAGE)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    payload = build(dataset(a.tables))
    if a.out.is_symlink():
        raise ValueError("Unexpected link")
    if a.verify:
        if a.out.read_bytes() != payload:
            raise ValueError("Different exercise")
    else:
        with a.out.open("xb") as f:
            f.write(payload)
    print(digest(a.out), len(payload))


if __name__ == "__main__":
    main()
