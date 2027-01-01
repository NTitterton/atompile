"""Build and check a portable one-sweep launch game from the paid observation records."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from atombench import launch
from atompile import indexed_motion as layout
from atompile import repair_budget as game
from atompile import shared_gains as finer
from atompile.fetch import digest

PINS = {
    "site/blanks.js": "9d8eb24039c33be4b5bb5040a4310e50fa42810d753444b1e78a8032bd2161d3",
    "site/carve.js": "bffd11d8601c4fcc97ecb5cb35ccf039243ffc69f76d94b9478f8794291bb28e",
    "site/renderer.js": "71a5d5d2a455e49aef30cab9699eb93d3c51d5949a20d1913710259553e88450",
    "reports/gallery-two-cuts.json": "49fb38c83ce6333d391bc35cfce9aad16b5f5d8c506d824c8d664988ab9232ec",
    "reports/gallery-two-cuts-check.json": "1d27d7766614e868fc5c058985eff16d994e9582159bb2245971928964d7f9bc",
    "reports/inspection-drawings.json": "ea0950cf3e2323e11849db7fe4331753e911226643671c0b8b43df5f62e303cd",
    "reports/inspection-initial.json": "0a257e76963fe5d72cc63e591e7ad91b556423b59c427dfd8f2a1fb39e8b1083",
    "reports/inspection-alternatives.json": "81b4cbf32fd492bfe9082221dfbc80caa61c1cedb8dd9b151153c70c6dd70d37",
    "reports/inspection-steps.json": "c709533d67f46ae836b26100460d768c8fe137f40a663401ef097bb7f6c6a175",
    "reports/repair-orders.json": "bbbdaea0bf8ffe568485f903c6b0ac04e75835bf89c6c50ae77e9aecba4d5e34",
    "reports/repair-budget.json": "3b259eeef7894ccc26decec842bfd25ff5a010e92ddad9d2af95ef366b0fa17b",
    "reports/repair-budget-steps.json": "6470d76a0de09092646dff6cf9bb8a320d340b5fa693faa7fafa8cde64c1eb28",
    "reports/shared-gains-plan.json": "3bb3561200990499ba3581ea9a7cc3520d5aeb5b32626aed737fc9feefa79743",
    "src/atombench/launch.py": "b38c2e69b9cc02446688642dcc62af838a4505afa13648f1f91a87915b4cbaa7",
    "src/atompile/repair_budget.py": "db80a454b1fd9f7df83b0a238f32c207ef3c29933d320937222250740bbf5dfc",
    "src/atompile/repair_orders.py": "6559bbe2cb4e09df5316b434f65e1113df9b99ac4a584e5c54adf07abe6d2b07",
    "src/atompile/shared_gains.py": "35e532d674a2113f221d68ef8f4e363e32f927e6e4029afda0ebc0d158d7274f",
    "src/atompile/indexed_motion.py": "ab9e908748981d78ad241c1f0f4e0f89722be4fb9498fafe5bf1d23c663f4a70",
}
OUT = Path("reports/gallery-sweep.json")
DATA = Path("site/sweeps.js")
N = game.p.EVAL
D = game.D
T = game.T
EXAMPLE = 421
TEAMS = (
    "league",
    "ridge",
    "league-ridge",
    "league-adjacent",
    "margin-league",
    "adjacent",
    "margin",
    "fixed",
    "supervised",
    "neighbors",
    "base",
)
encode = game.c.write


def mask_bytes(bits):
    """One byte for eight starts. The lowest bit is the first start."""
    if bits.dtype != bool or bits.shape[-1] != 128:
        raise ValueError("Incomplete launch vector")
    raw = np.packbits(bits, axis=-1, bitorder="little")
    if not np.array_equal(np.unpackbits(raw, axis=-1, bitorder="little"), bits):
        raise ValueError("Start bit order")
    return raw.tobytes()


def b64(data):
    return base64.b64encode(data).decode("ascii")


def compress(tape):
    """Each move starts with 128 + action. Follow it with the observed launch indices."""
    result = bytearray()
    current = None
    for n, v in enumerate(tape):
        if v == game.EMPTY:
            if any(t != game.EMPTY for t in tape[n:]):
                raise ValueError("Nonterminal padding")
            break
        if not 0 <= v < D * T * 2:
            raise ValueError("Wrong edit")
        action, start = divmod(v >> 1, T)
        if action != current:
            result.append(action + T)
            current = action
        result.append(start)
    return bytes(result)


def decompress(raw, after):
    if len(raw) > T + D or len(after) != D * T // 8:
        raise ValueError("Invalid trace")
    picks = []
    current = None
    done = set()
    probes = set()
    for value in raw:
        if value >= T:
            current = value - T
            if current >= D or current in done or (done and not probes):
                raise ValueError("Bad action marker")
            done.add(current)
            probes.clear()
        else:
            if current is None or value in probes or len(picks) >= T:
                raise ValueError("Missing action, repeated start or excessive budget")
            probes.add(value)
            idx = current * T + value
            passed = after[idx // 8] >> (idx % 8) & 1
            picks.append(2 * idx + passed)
    if raw and not probes:
        raise ValueError("Empty visit")
    return picks + [game.EMPTY] * (T - len(picks))


def records(archive, summary, binary, completed):
    if set(archive) != set(TEAMS) or set(completed) != set(TEAMS):
        raise ValueError("Wrong panel of players")
    data = {}
    n = 0
    for name in TEAMS:
        item = archive[name]
        tape = game.c.unpacked(item["queries"], "<u2", (N, T))
        calls = attempts = 0
        rows = []
        critical = 0
        for j, (values, status) in enumerate(
            zip(tape.tolist(), completed[name].tolist(), strict=True)
        ):
            packed = compress(values)
            if decompress(packed, binary[j]) != values:
                raise ValueError("Changed an observed launch")
            cost, move, _, depth = status
            markers = sum(x >= T for x in packed)
            if (markers, len(packed) - markers) != (depth, cost):
                raise ValueError("Different number of paid calls")
            attempts += depth
            calls += cost
            critical += int(cost == T and move >= 0)
            rows.append(b64(packed))
        card = summary["teams"][name]
        if calls != card["calls"] or attempts != card["attempts"]:
            raise ValueError("Score disagreement")
        n += calls
        data[name] = dict(
            calls=calls,
            attempts=attempts,
            last=critical,
            verified=card["verified"],
            single=card["single"],
            sha256=hashlib.sha256(tape.tobytes()).hexdigest(),
            turns=rows,
        )
    return n, data


def episode(word):
    edits = launch.edits(word)
    if edits != list(game.p.game.edits(word))[1:]:
        raise ValueError("Different gear edit order")
    return edits


def screen(panel, old, after):
    if (
        old.shape != (N, T)
        or after.shape != (N, D, T)
        or len(panel["drafts"]) != N
        or len(set(panel["drafts"])) != N
        or not np.isin(old, [0, 1, 2]).all()
    ):
        raise ValueError("Invalid starting fields")
    binary = []
    drafts = []
    for i, w in enumerate(panel["drafts"]):
        episode(w)
        block = mask_bytes(after[i])
        binary.append(block)
        drafts.append([w, b64(mask_bytes(old[i] > 0)), b64(mask_bytes(old[i] == 2)), b64(block)])
    return drafts, binary


def shorter():
    names, states = finer.fields()
    blocks = []
    for row in names:
        blocks.append(
            b64(
                b"".join(
                    states[w][step].to_bytes(T // 8, "little") for w in row for step in finer.FINE
                )
            )
        )
    return blocks


def build():
    for name, pin in PINS.items():
        path = Path(name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed source " + name)
    plan, completed = game.recount(PINS[str(game.rules.PLAN)], PINS[str(game.OUT)])
    source, old, after, _ = game.inputs()
    if plan != source:
        raise ValueError("Mismatched panel")
    article = game.c.bound(game.OUT, PINS[str(game.OUT)])
    drafts, bits = screen(plan, old, after)
    seq = json.loads(gzip.decompress(game.RAW.read_bytes()))
    total, tracks = records(seq, article, bits, completed)
    steps = shorter()
    if (
        len(steps) != 32
        or drafts[EXAMPLE][0] != "3122111001112221"
        or completed["league"][EXAMPLE].tolist() != [128, 30, 125, 3]
        or total != 2_734_624
    ):
        raise ValueError("Changed trial or worked example")
    starts = [layout.start(i) for i in range(T)]
    if len(set(starts)) != T or any(m[0] != i // 8 for i, m in enumerate(starts)):
        raise ValueError("Changed starting poses")
    share = game.c.bound(finer.PLAN, PINS[str(finer.PLAN)])
    gains = [[r["draft"], r["move"], r["field"]["shared"]] for r in share["choices"]]
    payload = dict(
        version=1,
        drafts=drafts,
        starts=starts,
        tracks=tracks,
        order=list(TEAMS),
        fine=steps,
        example=EXAMPLE,
        gains=gains,
        pins=PINS,
        opportunities=article["opportunities"],
    )
    raw = b"window.nanoSweeps=" + encode(payload).rstrip() + b";\n"
    summary = dict(
        version=1,
        bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        program=digest(Path(__file__)),
        sources=PINS,
        calls=total,
        matchups=N * len(TEAMS),
        starts=N * (D + 1) * T,
        shorter=len(steps) * (D + 1) * T * 2,
        verified={k: v["verified"] for k, v in tracks.items()},
        last={k: v["last"] for k, v in tracks.items()},
        example=EXAMPLE,
    )
    return raw, encode(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    verify = parser.parse_args().verify
    if any(f.is_symlink() or f.exists() != verify for f in (DATA, OUT)):
        parser.error("Start in a fresh checkout or verify the existing files")
    raw, receipt = build()
    if not verify:
        from nanollm.workshop import inspection_trials

        for dest in (DATA, OUT):
            inspection_trials.search.m.f.budget(dest.parent, 8.3, 2 * len(raw))
    for path, value in [(DATA, raw), (OUT, receipt)]:
        if verify:
            if path.read_bytes() != value:
                raise ValueError("Changed replay")
        else:
            with path.open("xb") as f:
                f.write(value)
        print(path, digest(path), len(value), flush=True)


if __name__ == "__main__":
    main()
