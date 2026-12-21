"""Export blind full-cycle questions from the verified test inputs. No outcome files needed."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import shortlist

from atompile.snapshot import Snapshot
from nanollm.gears.cycle_game import ProposalSet
from nanollm.gears.cycle_inputs import METADATA, TABLE, Inputs
from nanollm.gears.tournament import fingerprint

INPUTS = Path("artifacts/experiments/cycle-inputs")
NAME = Path("examples/drive/cycle-questions.jsonl.gz")


def export(snapshot, panel):
    """Keep only public proposal observations and request fields needed for paired resampling."""
    sets = Inputs.read(snapshot, "test")
    prompt_rows = [
        r for b in snapshot.batches(TABLE, "test") for r in b.select(METADATA.names).to_pylist()
    ]
    groups = Counter()
    output = []
    for obs, row, reference in zip(sets.requests, prompt_rows, panel["requests"], strict=True):
        b = reference["brief"]
        if (
            ProposalSet.from_row(row) != obs
            or obs.id != reference["id"]
            or row["mesh"] != b["mesh"]
            or list(obs.codes) != reference["moves"]
            or f"Warm start, {b['pitch']} ps per pitch, viscous load {b['load']:+d} pN nm."
            not in obs.prompt
        ):
            raise ValueError("Changes to the frozen questions or candidate order")
        groups[b["mesh"], b["load"], b["pitch"]] += 1
        item = dict(**row, load_pn_nm=b["load"], pitch_ps=b["pitch"])
        output.append(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    if len(groups) != 24 or set(groups.values()) != {4}:
        raise ValueError("Unbalanced test cells")
    return ("\n".join(output) + "\n").encode()


def save(path, raw, verify):
    if verify or path.exists():
        if gzip.decompress(path.read_bytes()) != raw:
            raise ValueError(f"Different questions in {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f, gzip.GzipFile(fileobj=f, filename="", mode="wb", mtime=0) as g:
        g.write(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=INPUTS)
    p.add_argument("--out", type=Path, default=NAME)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    source = json.loads(Path("reports/cycle-inputs.json").read_bytes())
    snap = Snapshot(args.inputs, sha256=source["sha256"])
    if args.out.resolve().is_relative_to(snap.root.resolve()):
        p.error("Keep the exam separate from the inputs")
    panel = shortlist.recover(Path("reports"))
    if fingerprint(panel) != json.loads(Path("reports/league-test.json").read_bytes())["shortlist"]:
        raise ValueError("Changed shortlist")
    raw = export(snap, panel)
    save(args.out, raw, args.verify)
    print(len(raw.splitlines()), "requests", len(raw), "bytes", hashlib.sha256(raw).hexdigest())
