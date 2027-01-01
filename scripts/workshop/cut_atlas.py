"""Build the portable Cut Walk practice page, with the measured stage explicitly gated."""

from __future__ import annotations

import argparse
import base64
import gzip
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from scripts.workshop import cut_walk as runner
from scripts.workshop import gallery_cuts as source

game, policies = runner.game, runner.model
PLAN = "f8cafa74473dc7f8e003aafee922adb37f9d85337e71c62bce20df94b16b43ca"
GEOMETRY = "ec4bd55eb5e6e94fb723f3ed509e02bf5228ab9da5e730641a1f3927563834d9"
TEMPLATE = Path(__file__).with_suffix(".html")
PAGE = Path("examples/benchmark/cut-walk.html")
REPORT = Path("reports/cut-atlas.json")
MARK = b"__WHEEL_DATA__"


def pack(points, numbers):
    offset = np.asarray(points, dtype=float) - np.asarray([81.5, 0, -5.75])
    if (
        offset.shape != (len(numbers), 3)
        or np.shape(numbers) != (len(numbers),)
        or not np.isin(numbers, [1, 6]).all()
        or not np.isfinite(offset).all()
        or (len(offset) and np.abs(offset).max() > 64)
    ):
        raise ValueError("Different rotor dimensions or elements")
    return np.column_stack((np.rint(offset * 100), numbers)).astype(int).tolist()


def geometry(board):
    check = {
        name: pin
        for name, pin in source.PINS.items()
        if name in (str(source.NOTICE), str(source.atlas.OUT), str(source.prior.OUTPUT))
    }
    check[str(source.OUTPUT)] = GEOMETRY
    if len(check) != 4 or any(
        Path(k).is_symlink() or digest(Path(k)) != v for k, v in check.items()
    ):
        raise ValueError("Changed gallery or source license")
    data = source.material(source.OUTPUT, source.PREFIX)
    driver, body = source.cuts.stock()
    parent, _ = source.study.start()
    origin, ref = source.reference(driver, body.build(parent["removed"]))
    if data["geometry"] != ref or data["cad_notice"] != source.NOTICE.read_text():
        raise ValueError("Different Move 42 or credit")
    bank = {tuple(row["paths"]): row for row in data["candidates"] if "change" in row}
    chains = [row["local"] for row in data["chains"]]
    deltas = {}
    for name, info in board["gears"].items():
        row = bank[tuple(info["paths"])]
        change = row["change"]
        if (
            row["group"] != info["group"]
            or row["mass"] != game.MASS[info["group"]]
            or [round(row["forecast"][s] * 1000) for s in game.LABELS] != info["estimate_udeg"]
        ):
            raise ValueError("Different drawing or signed estimates")
        z, _, bonds = source.restore(origin, change)
        if sorted(i for i in change["drop"] if origin[0][i] == 6) != sorted(
            i for k in info["paths"] for i in chains[k]
        ):
            raise ValueError("Unmatched carbon sites")
        caps = np.frombuffer(base64.b64decode(change["xyz"], validate=True), "<f8").reshape(-1, 3)
        deltas[name] = dict(
            drop=change["drop"],
            caps=pack(caps, np.ones(len(caps), int)),
            atoms=len(z),
            bonds=len(bonds),
            sha256=change["digest"],
        )
    return dict(
        parent=pack(origin[1], origin[0]), chains=chains, changes=deltas, notice=data["cad_notice"]
    ), check


def layout(board, part):
    """Arrange each connected component separately. Positions have no physical units."""
    n = len(part)
    index = {k: j for j, k in enumerate(part)}
    adj = np.zeros((n, n))
    for k, i in index.items():
        for v in board["gears"][k]["neighbors"]:
            adj[i, index[v]] = 1.0
    if not np.array_equal(adj, adj.T):
        raise ValueError("Asymmetric path")
    t = np.arange(n) * 2.39996323
    xy = np.column_stack((np.cos(t), np.sin(t))) * np.sqrt((np.arange(n) + 0.5) / n)[:, None]
    distance = 1.55 / n**0.5
    for turn in range(220):
        gap = xy[:, None, :] - xy[None, :, :]
        radius = np.sqrt((gap**2).sum(2) + 1e-8)
        force = (
            distance**2 / radius**2
            - adj * radius / distance
            + np.maximum(0, distance / radius - 1) * 25
        )
        pull = (gap * force[:, :, None]).sum(1) - xy * 0.9
        max_step = 0.15 * (1 - turn / 225)
        xy += (
            pull
            * np.minimum(0.028, max_step / np.maximum(0.01, np.linalg.norm(pull, axis=1)))[:, None]
        )
    xy -= 0.5 * (xy.max(0) + xy.min(0))
    xy /= np.max(np.abs(xy), axis=0)
    out = np.rint(1000 * xy).astype(int).tolist()
    if len(set(map(tuple, out))) != n:
        raise ValueError("Overlapping nodes")
    return out


def spring(board):
    return {
        k: "".join("1" if 20000 <= v <= 40000 else "0" for v in row["estimate_udeg"])
        for k, row in board["gears"].items()
    }


def measured(board, pin):
    if not pin or runner.REPORT.is_symlink() or digest(runner.REPORT) != pin:
        raise ValueError("Pin the published Cut Walk results")
    d = game.read("cut-walk", pin)
    if (
        d["plan"] != PLAN
        or d["protocol"] != runner.PROTOCOL
        or runner.PATHS.is_symlink()
        or digest(runner.PATHS) != d["paths"]
    ):
        raise ValueError("Changed comparison or routes")
    answers = game.answer_key(board, d["forces"])
    tables = game.read("cut-walk-forecasts", d["forecasts"])
    if tables["plan"] != PLAN or tables["unit"] != policies.UNIT:
        raise ValueError("Wrong comparison inputs")
    decision, routes, hashes = runner.tournament(board, tables, d["forces"], False)
    if d["decision"] != decision or d["submissions"] != hashes:
        raise ValueError("Different Cut Walk results")
    with gzip.open(runner.PATHS, "rb") as stream:
        if stream.read(runner.LIMIT + 1) != runner.signs.p.encode(routes):
            raise ValueError("Different path history")
    return dict(
        answers=answers,
        players=routes,
        ceilings={
            k: v["best"]
            for group in decision["groups"].values()
            for k, v in group["reference"]["by_start"].items()
        },
        averages={
            k: v["expectation"]
            for g in decision["groups"].values()
            for k, v in g["reference"]["by_start"].items()
        },
    )


def inputs(pin=None):
    board, plan = runner.registration()
    if runner.signs.p.encode(plan) != runner.PLAN.read_bytes() or digest(runner.PLAN) != PLAN:
        raise ValueError("Use the published exchange rules")
    body, sources = geometry(board)
    xy = {
        k: point
        for parts in board["components"].values()
        for part in parts
        for k, point in zip(part, layout(board, part), strict=True)
    }
    results = dict(answers=spring(board), players={}) if pin is None else measured(board, pin)
    return dict(board=board, rotor=body, xy=xy, results=results, measured=bool(pin)), sources


def build(pin=None):
    data, src = inputs(pin)
    content = game.files.encode(data).replace(b"<", b"\\u003c")
    template = TEMPLATE.read_bytes()
    if template.count(MARK) != 1 or b"</" in content or len(content) > 1_500_000:
        raise ValueError("Unsafe page content")
    html = template.replace(MARK, content)
    receipt = dict(
        version="cut-atlas-1",
        plan=PLAN,
        grade=pin,
        sha256=game.files.digest(html),
        bytes=len(html),
        payload=game.files.digest(content),
        drawings=len(data["board"]["gears"]),
        edges=sum(game.EDGES.values()),
        players=len(data["results"]["players"]),
        sources=src,
        atoms=sum(row["atoms"] for row in data["rotor"]["changes"].values()),
        generator=digest(Path(__file__)),
        template=digest(TEMPLATE),
    )
    return html, receipt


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
