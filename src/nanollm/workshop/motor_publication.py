"""Release the 120B torque editor with one complete, directly checkable decision."""

from __future__ import annotations

from pathlib import Path

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import decoder, text
from nanollm.rival import evaluation as ev
from nanollm.rival import game, league, program

from . import adapter, assess, head, study
from . import motor_game as g
from . import motor_live as live
from . import motor_panels as panels
from . import motor_play as play

NAME = "motor-repair"
STAGE = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/motor-repair-export.json")
CHECK = Path("reports/motor-repair-peft.json")
CARD = Path("cards/motor-repair.md")
PATHS = {"motor": "."}
FAULTS = (
    "pass",
    "unseated",
    "slipped",
    "collision",
    "work_balance",
    "clearance",
    "support",
    "ratio_or_speed",
    "phase",
)


def architecture(base):
    return dict(
        base,
        grammar=dict(
            base["grammar"], faults=list(FAULTS), diagnosis=g.settings()["search"]["diagnosis"]
        ),
    )


def factors(root, info, models):
    """Only the diagnostic labels differ. The vocabulary, masks and ranks are unchanged."""
    base = dict(adapter.architecture(info["grammar"]["token_ids"]), paths=PATHS)
    if info != architecture(base):
        raise ValueError("Changed motor grammar or model dimensions")
    return adapter.read(root, base, models, layout=PATHS)


def single(prompt, output):
    return dict(
        conditioning=fingerprint(dict(prompts=[prompt], policies=["motor"])),
        codes=[output["code"]],
        probabilities=[output["probabilities"]],
        tokens=[output["tokens"]],
    )


def check_response(example, *, contacts=False, manual=False):
    """Settle the diagnosis and the measured choice without loading any model weights."""
    opening = game.Build(*example["opening"])
    request = game.Installation(*example["installation"])
    observations = g.verify(
        [example["observations"]], [opening], [request], g.mode("search"), contacts=contacts
    )[0]
    prompt = g.describe(opening, request, observations)
    if manual:
        if any(k in example for k in ("prediction", "model")):
            raise ValueError("A manual edit must not contain a model prediction")
        move = program.Edit.parse(example["manual_edit"])
    else:
        if "manual_edit" in example:
            raise ValueError("Expected the model prediction")
        prediction = example["prediction"]
        (move,) = assess.verify_greedy(single(prompt, prediction), [prompt], ["motor"])
    proposal = move.apply(opening)
    if (
        example["prompt"] != prompt
        or example["diagnosis"] != g.diagnosis(observations)
        or proposal.program != example["proposed"]
    ):
        raise ValueError("Different torque input, diagnosis or edit")
    values = g.verify(
        [example["test"][k] for k in ("opening", "motor")],
        [opening, proposal],
        [request] * 2,
        g.mode("test"),
        contacts=contacts,
    )
    if proposal == opening and values[0] != values[1]:
        raise ValueError("An unchanged deployment received different scores")
    return {
        name: dict(
            build=b.program,
            score=game.grade(rows),
            passes=sum(r["admissible"] for r in rows),
            failures=[r["failures"] for r in rows],
        )
        for name, b, rows in zip(
            ("opening", "manual" if manual else "motor"), (opening, proposal), values, strict=True
        )
    }


def first_example(root, book):
    chosen = []
    live.proposals(
        root,
        emit=lambda row, msg, moves: (
            chosen.append((row, msg, moves)) if row["index"] == 0 else None
        ),
    )
    ((item, prompt, answers),) = chosen
    observation = league.restore(ev.record_path(root / "readings", 0))
    test = league.restore(ev.record_path(root / "live", 0))
    options = test["case"]["groups"]
    selected = {k: test["measurements"][options[k][0]] for k in ("opening", "motor")}
    if (
        item != book["requests"][0]
        or observation["case"] != live.readings()["cases"][0]
        or test["case"] != live.plan(book)["cases"][0]
    ):
        raise ValueError("Expected the first of the 96 motor requests")
    return dict(
        index=0,
        opening=item["opening"],
        installation=observation["case"]["installation"],
        diagnosis=item["diagnosis"],
        prompt=prompt,
        observations=observation["measurements"][0],
        prediction=dict(**answers["motor"], code=item["codes"]["motor"]),
        proposed=item["builds"]["motor"],
        test=selected,
    )


def check_bundle(folder, sha):
    receipt = integrity.verify(folder, sha256=sha)
    if (
        receipt.get("experiment") != integrity.MOTOR_EDIT
        or digest(folder / "settings.json") != study.PIN
        or digest(folder / "motor.json") != g.PIN
    ):
        raise ValueError("Wrong motor adapter")
    report = play.read(folder / "results.json")
    book = play.read(folder / "selection.json")
    history = play.read(folder / "league.json")
    cfg = g.settings()
    origin = book["models"]
    run = cfg["search"]
    if (
        report["selection"] != digest(folder / "selection.json")
        or report["models"] != origin
        or origin["updates"] != digest(folder / "league.json")
        or origin["base"] != study.settings()["revision"]
        or origin["sft"] != cfg["anchor"]
        or origin["reference"] != cfg["reference"]
        or history["arm"] != "motor"
        or origin["motor"] != history["adapter"]
        or any(v["protocol"] != g.PIN for v in (book, report, history))
        or history["launches"] != run["launches"]
        or [v["index"] for v in history["rounds"]] != list(range(run["rounds"]))
        or any(v["designer"] is None for v in history["rounds"])
        or len(history["final"]) != run["lanes"]
        or report["behavior"] != live.behaviors(book)
        or len(book["requests"]) != cfg["deployment"]["requests"]
        or live.plan(book)["cases"][0]["installation"] != panels.conditions("live")[0].vector
    ):
        raise ValueError("Inconsistent motor search or test record")
    row = play.read(folder / "example.json")
    first = book["requests"][0]
    if (
        row["index"] != 0
        or row["opening"] != first["opening"]
        or row["diagnosis"] != first["diagnosis"]
        or row["prediction"]["code"] != first["codes"]["motor"]
        or row["proposed"] != first["builds"]["motor"]
        or row["installation"] != panels.conditions("live")[0].vector
    ):
        raise ValueError("Different public motor request")
    check_response(row)
    info = play.read(folder / "architecture.json")
    return receipt, info, factors(folder, info, origin)


def build(root, dest, sha):
    book = live.locked(root / "editor", sha)
    with league.lock(root / "motor", verify=True):
        training = play.run("motor", root)
    if training != play.read(g.report("motor")) or book["models"] != live.origins():
        raise ValueError("Different training run")
    compare_lock(play.read(live.REPORT), live.measure(root / "editor", sha))
    codec = text.Encoding("gpt-oss")
    final = training["rounds"][-1]["index"]
    learned = root / "motor" / f"round-{final:03}" / "adapter.safetensors"
    base = adapter.write(dest, {"motor": learned}, head.vocabulary(codec), layout=PATHS)
    info = architecture(base)
    atomic_json(dest / "architecture.json", info)
    for filename, path in {
        "README.md": CARD,
        "settings.json": study.CONFIG,
        "motor.json": g.CONFIG,
        "selection.json": live.SEAL,
        "results.json": live.REPORT,
        "league.json": g.report("motor"),
    }.items():
        (dest / filename).write_bytes(path.read_bytes())
    example = first_example(root / "editor", book)
    if len(codec.prompt(example["prompt"])) != example["prediction"]["tokens"]:
        raise ValueError("Incorrect example tokenization")
    atomic_json(dest / "example.json", example)
    manifest = dest / "manifest.json"
    cells = {
        k: dict(bytes=(dest / k).stat().st_size, sha256=digest(dest / k))
        for k in sorted(integrity.head_files(integrity.MOTOR_EDIT))
    }
    atomic_json(manifest, dict(experiment=integrity.MOTOR_EDIT, files=cells))
    receipt, _, _ = check_bundle(dest, digest(manifest))
    return dict(
        model=receipt,
        settings=g.PIN,
        selection=sha,
        results=digest(live.REPORT),
        card=digest(CARD),
        models=book["models"],
        sources=study.identity([adapter, decoder, program, head, g, play, live]),
        export=digest(Path(__file__)),
    )
