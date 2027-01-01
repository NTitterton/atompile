"""Assemble an offline First Miss exercise. Include force labels only on explicit replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from atompile import cut_recipe as recipe
from atompile import first_miss as policy
from atompile import free_states, return_exchange
from atompile.fetch import digest
from examples.benchmark import first_miss as game
from nanollm.workshop import cut_archive
from scripts.workshop import cut_walk as runner

PLAN = "986c9edf2277e6564e143c49fddad9ea7d957b3e645237e55952a703ed91b594"
NOTICE = Path("third_party/Diamond_Machine_Parts.LICENSE")
CREDIT = "43ff979cc21be8d41bd92072ef0e5b81b44432f9cd932869659436d6e643c5af"
TEMPLATE = Path(__file__).with_suffix(".html")
PAGE = Path("examples/benchmark/first-miss.html")
REPORT = Path("reports/miss-desk.json")
MARK = b"__MISS_PANEL__"


def points(part):
    # Determine load-bearing carbon sites before rounding for display. Port 8
    # denotes a clamp, 9 denotes a site with no applied force or clamp.
    z, x = part.numbers, part.xyz
    code = np.full(len(z), 9, dtype=int)
    for j in range(8):
        hub, force = free_states.field(z, x, j)
        hit = np.any(force != 0, axis=1)
        if np.any(hit & (hub | (code != 9))):
            raise ValueError("Overlapping load sectors")
        code[hit] = j
    code[hub] = 8
    if np.max(np.abs(x)) > 60 or not np.isfinite(x).all() or np.any(code[z == 1] != 9):
        raise ValueError("Invalid local frame")
    return np.column_stack((np.rint(x * 100), z, code)).astype(int)


def geometry(cases):
    lab, _, _ = cut_archive.stock(dict(recipe=recipe.load()))
    ref = lab.follower(recipe.rule.START)
    parent = points(ref)
    rows = list(map(tuple, parent.tolist()))
    lookup = {v: i for i, v in enumerate(rows)}
    if len(lookup) != len(ref.numbers):
        raise ValueError("Display precision loses sites")
    parts = []
    for q in cases:
        name = q["name"]
        wheel = lab.follower(name)
        x = q["inputs"]
        if (
            x["mass_mDa"] != lab.driver.mass_mDa + wheel.mass_mDa
            or q["carbon_sha256"] != return_exchange.stamp(lab.removed(name))
            or lab.selection(name)[0] != q["group"]
        ):
            raise ValueError("Changed case identity")
        displayed = points(wheel)
        ids = [lookup.get(tuple(v), -1) for v in displayed.tolist()]
        kept = {v for v in ids if v != -1}
        drop = sorted(set(range(len(parent))) - kept)
        extra = displayed[np.asarray(ids) < 0]
        if (
            np.any(parent[drop, -1] != 9)
            or np.any(extra[:, 3] != 1)
            or len(kept) + len(extra) != len(displayed)
            or len(set(map(tuple, extra.tolist()))) != len(extra)
        ):
            raise ValueError("Changed loaded atom or repeated rounded position")
        parts.append(
            dict(drop=drop, extra=extra.tolist(), atoms=len(wheel.numbers), hash=wheel.signature())
        )
    if len(parts) != game.N or len({r["hash"] for r in parts}) != game.N:
        raise ValueError("Need 196 distinct labeled drawings")
    return dict(parent=parent.tolist(), parts=parts)


def results(cases, orders, pin):
    if not pin or pin != game.PINS.get("first-miss"):
        raise ValueError("Need the published First Miss digest")
    reference = game.read("first-miss")
    forces = game.read("all-cuts")
    truth = game.truth(cases)
    check = game.verify(cases, truth, orders, reference)
    if check["checked"] != 35:
        raise ValueError("Incomplete grades")
    readings = []
    for q in cases:
        row = forces["results"][q["name"]]["directions"]
        readings.append(
            [
                {k: row[tag][k] for k in ("status", "valid", "along_mdeg", "returns", "passed")}
                for tag in game.LABELS
            ]
        )
    return dict(reasons=truth, readings=readings)


def board(pin=None):
    data, receipt = policy.locked(PLAN)
    _, cases = game.inputs()
    orders = game.plans(cases)
    if (
        game.PINS["miss-orders"] != PLAN
        or cases != data["evaluation"]
        or receipt["orders"] != orders
        or set(orders) != set(policy.METHODS)
    ):
        raise ValueError("Different schedules")
    source = receipt["inputs"]
    predictions = policy.checked(policy.p.PRED, source[str(policy.p.PRED)])["decisions"]
    league = predictions["probabilities"]["league"]
    if [q["name"] for q in cases] != predictions["names"]:
        raise ValueError("Changed probabilities")
    fields = [
        dict(
            id=game.ident(i),
            name=q["name"],
            group=q["group"],
            mass=q["inputs"]["mass_mDa"],
            estimate=q["inputs"]["estimate_udeg"],
            prob=league[i],
        )
        for i, q in enumerate(cases)
    ]
    different = [i for i in range(len(cases)) if orders["margin"][i][0] != orders["league"][i][0]]
    if different != [1, 51, 195]:
        raise ValueError("Different first-test disagreements")
    ready = dict(cases=fields, signs=list(game.LABELS), orders=orders, different=different)
    if pin is not None:
        ready["answers"] = results(cases, orders, pin)
    return cases, ready


def build(pin=None):
    if NOTICE.is_symlink() or digest(NOTICE) != CREDIT:
        raise ValueError("Missing source credit")
    cases, panel = board(pin)
    rotor = geometry(cases)
    payload = dict(**panel, rotor=rotor, notice=NOTICE.read_text())
    content = game.files.encode(payload).replace(b"<", b"\\u003c")
    template = TEMPLATE.read_bytes()
    if template.count(MARK) != 1 or b"</" in content or len(content) > 1_600_000:
        raise ValueError("Unsafe or excessive exercise data")
    html = template.replace(MARK, content)
    src = {
        str(NOTICE): CREDIT,
        str(recipe.PLAN): recipe.PIN,
        str(policy.p.PRED): policy.settings()["sources"][str(policy.p.PRED)],
        "reports/sign-examples.json": game.PINS["sign-examples"],
    }
    if pin:
        src["reports/all-cuts.json"] = game.PINS["all-cuts"]
    note = dict(
        version="miss-desk-1",
        plan=PLAN,
        grade=pin,
        sha256=game.files.digest(html),
        bytes=len(html),
        payload=game.files.digest(content),
        drawings=len(cases),
        players=len(panel["orders"]),
        sources=src,
        atoms=sum(row["atoms"] for row in rotor["parts"]),
        generator=digest(Path(__file__)),
        template=digest(TEMPLATE),
    )
    return html, note


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grade", help="Use real tests only with a published result SHA-256")
    ap.add_argument("--page", type=Path, default=PAGE)
    ap.add_argument("--receipt", type=Path, default=REPORT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if any(k.is_symlink() or k.exists() == args.write for k in (args.page, args.receipt)):
        ap.error("Write fresh outputs or verify existing files")
    html, note = build(args.grade)
    runner.put(args.receipt, note, args.write)
    if args.write:
        with args.page.open("xb") as f:
            f.write(html)
    if args.page.read_bytes() != html:
        ap.error("Different page")
    print(note["sha256"], note["players"], note["atoms"], len(html))


if __name__ == "__main__":
    main()
