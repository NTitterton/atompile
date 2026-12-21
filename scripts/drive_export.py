"""Make a portable self-play pack from the frozen moving measurements."""

import argparse
import gzip
import io
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from atompile.fetch import atomic_json, digest
from atompile.tasks import seed
from nanollm import drive_game as portable
from nanollm.gears import bank, kinetic, moving, transfer
from nanollm.posttrain.moving_arena import MovingBrief
from nanollm.revision import episode
from nanollm.revision.questions import original_path, originals

RECIPE = "published-preview-v1"


def pick(rows, role):
    if role == "test":
        return [r for _, r in transfer.select(rows, 3)]
    groups = defaultdict(list)
    for r in rows:
        b = MovingBrief(**json.loads(r.details))
        groups[b.mesh, b.load, b.pitch].append(r)
    chosen = []
    split = "train" if role == "play" else role
    for key in itertools.product(bank.GEARS[split], kinetic.DUTY, moving.SPEEDS):
        chosen.append(min(groups[key], key=lambda r: seed(f"{RECIPE}/{role}/{r.id}")))
    return chosen


def export_row(r):
    b = MovingBrief(**json.loads(r.details))
    game = b.payoffs()
    if game.teacher != r.answer or r.actions != portable.ACTIONS:
        raise ValueError("Changed original menu or label")
    feedback = episode.feedback(b.outcomes(), b, r.actions)
    episode.history_score(game, dict(attempts=feedback))
    values = []
    for i, item in enumerate(feedback):
        hit = bool(game.feasible[i, game.center])
        entry = portable.Attempt(**item, nominal_pass=hit, line=episode.measurement(item))
        values.append([getattr(entry, k) for k in list(portable.Attempt.__annotations__)[1:]])
    return dict(id=r.id, mesh=r.object, prompt=r.prompt, table=values)


def verify(file, sources):
    records = portable.load(file)
    for role, original in sources.items():
        for item, ex in zip(records[role], original, strict=True):
            if (item.id, item.prompt) != (ex.id, ex.prompt):
                raise ValueError("Changed prompt")
            game = portable.DriveDuel()
            left, right = game.reset(item)
            for i in range(5):
                (left, right), _, done = game.step(ex.actions[i], ex.actions[-(i + 1)])
                if not done:
                    for view in (left, right):
                        state = episode.State(ex, tuple(x.code for x in view.history), True)
                        if state.text() != view.prompt or state.legal != view.legal:
                            raise ValueError("A portable history differs from the original prompt")


def build(dest, full):
    source = {}
    manifest = {}
    catalog = json.loads(Path("sources/catalog.json").read_bytes())
    cad = next(item for item in catalog if item["id"] == "moore")
    doc = dict(
        format=portable.FORMAT,
        geometry=dict(
            url=cad["origin"] + "/tree/" + cad["version"],
            license=Path("third_party/Diamond_Machine_Parts.LICENSE").read_text(),
        ),
        scope="Computed rigid-gear short screens. Each trial evaluates 36 conditions. No physical validation.",
        sampling="all" if full else RECIPE,
        menu=list(portable.ACTIONS),
        columns=list(portable.Attempt.__annotations__)[1:],
        instructions=episode.INTRO,
        finish=episode.END,
        source=manifest,
        rows={},
    )
    for role in portable.SPLITS:
        file = original_path(role)
        rows = originals(role)
        selected = rows if full else pick(rows, role)
        source[role] = selected
        manifest[role] = dict(
            file=digest(file),
            inputs=digest(file.with_suffix(".json")),
            count=len(selected),
            meshes=dict(Counter(r.object for r in selected)),
        )
        doc["rows"][role] = [export_row(r) for r in selected]
        print(role, len(selected), flush=True)
    dest.parent.mkdir(exist_ok=True, parents=True)
    partial = dest.with_name("." + dest.name + ".part")
    try:
        with (
            partial.open("wb") as sink,
            gzip.GzipFile(filename="", mode="wb", fileobj=sink, mtime=0, compresslevel=6) as binary,
            io.TextIOWrapper(binary, encoding="utf-8") as stream,
        ):
            json.dump(doc, stream, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
        del doc
        verify(partial, source)
        if dest.exists() and digest(dest) != digest(partial):
            raise FileExistsError("Choose a new destination for a different pack")
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    return dict(
        format=portable.FORMAT,
        sampling="all" if full else RECIPE,
        files=manifest,
        requests=sum(len(v) for v in source.values()),
        bytes=dest.stat().st_size,
        sha256=digest(dest),
        simulator={
            key: digest(file)
            for key, file in (
                ("arena", Path(portable.__file__)),
                ("feedback", Path(episode.__file__)),
                ("scores", Path(kinetic.__file__)),
                ("export", Path(__file__)),
            )
        },
    )


def opponents(preview, output):
    path = Path("runs/transfer/recipe.json")
    plan = transfer.prepare(
        transfer.read(Path("configs/transfer.json")),
        Path("runs/continuation/gpt-oss"),
        Path("runs/editor"),
        original_path("test"),
        Path("reports/revision-test.json"),
    )
    if plan != transfer.read(path) or tuple(transfer.SOURCES) != portable.MODELS:
        raise ValueError("Changed transfer test or model order")
    rows = portable.load(preview)["test"]
    proposals = {}
    for row, request in zip(rows, plan["requests"], strict=True):
        if row.id != request["id"]:
            raise ValueError("Different preview questions")
        proposals[row.id] = request["sequences"]
    atomic_json(
        output,
        dict(
            format=portable.FORMAT,
            preview=digest(preview),
            source=digest(path),
            placement=plan["selection"]["alternatives"],
            editor=plan["revision"],
            proposals=proposals,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, nargs="?", default=portable.PREVIEW)
    p.add_argument(
        "--opponents",
        type=Path,
        help="Add archived placement rankings for the preview's test requests",
    )
    p.add_argument(
        "--full", action="store_true", help="Use every original request in all four splits"
    )
    a = p.parse_args()
    if a.full and (a.dest == portable.PREVIEW or a.opponents):
        p.error("Use a separate path for the full pack")
    info = build(a.dest, a.full)
    print(info["requests"], info["sha256"], info["bytes"])
    atomic_json(a.dest.with_name(a.dest.name + ".receipt.json"), info)
    if a.opponents:
        opponents(a.dest, a.opponents)
