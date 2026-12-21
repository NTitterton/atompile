"""One operating request to a verified atomic machine, with no precomputed motion tables."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.tasks import fingerprint
from nanollm import replay
from nanollm.gears import installed, kinetic, moving, parts, retrofit, tandem, transfer
from nanollm.gears.mount_report import verify_trial
from nanollm.posttrain.arena import GEAR_ACTIONS

from . import design, episode

VERSION = "integrated-drive-v1"
FAILURES = {
    "No initial collision-free mesh": "blocked",
    "Initial load is outside the engagement": "unseated",
    "Unresolved initial load": "unresolved",
}


def spec(brief):
    """Accept the same operating grid as retrofit, without a chosen mounting action."""
    return installed.request(dict(version=installed.VERSION, brief=brief, action="220"))[1]


def state(result):
    status = result["status"]
    if status == "unseated":
        if result.get("reason") not in FAILURES:
            raise ValueError("Unknown engagement failure")
        status = FAILURES[result["reason"]]
    return kinetic.STATES.index(status)


def initial(brief, existing=None):
    """Use a single nominal trial to write the placement prompt."""
    action = brief.trial
    mount = retrofit.fixed_mount(brief, action)
    mesh = retrofit.mesh(brief.mesh, retrofit.STOCK)
    _, case, dt = next(retrofit.short_cases(brief, action))
    mode = dict(pitches=moving.PITCHES, dt=dt)
    observed = tandem.evaluate(mesh, mount, brief, case, **mode) if existing is None else existing
    verify_trial(
        observed,
        [0, 0, mount.span, mount.axial, mount.clock],
        case,
        mode,
        asdict(brief),
        follower_teeth=mesh.follower.teeth,
    )
    row = {k: float("nan") if v is None else v for k, v in observed.items()}
    row["state"] = state(observed)
    return brief.prompt(row), observed


def stress_reading(brief, code, results):
    """Match the order of the original drive tables, where the nominal case is in the middle."""
    count = kinetic.OFFSETS.shape[1]
    rows = [results[str(j)] for j in range(count)]
    if len(results) != count or next(iter(results)) != str(episode.CENTER):
        raise ValueError("Expected a nominal measurement followed by all the stresses")
    fields = {key: np.asarray([[r.get(key) for r in rows]], dtype=float) for key in moving.METRICS}
    fields["state"] = np.array([[state(r) for r in rows]])
    fields["completion"] = np.array(
        [
            [
                r["steps"] * moving.DT / (moving.PITCHES * r["pitch_ps"]) if r["steps"] else 0.0
                for r in rows
            ]
        ]
    )
    result = episode.feedback(fields, brief, [code])[0]
    score = transfer.scores(list(results.values()))
    if abs(result["robust"] - score["robust"]) > 1e-10 or result["passed"] != sum(
        r["admissible"] for r in rows
    ):
        raise ValueError("Feedback and physical score disagree")
    return result


def steps(brief, propose, *, existing=None):
    if existing is not None and (
        len(existing["observations"]) != 5 or existing.get("reference") is None
    ):
        raise ValueError("Expect one reference and five measured placements")
    base, trial = initial(brief, None if existing is None else existing["reference"])
    request = dict(version=installed.VERSION, brief=asdict(brief), id=fingerprint(base))
    codes = []
    seen = []
    log = []
    for i in range(5):
        prompt = episode.prompt(base, seen, True) if seen else base
        legal = tuple(c for c in GEAR_ACTIONS if c not in codes)
        req = design.request(request["brief"], tuple(codes), True)
        code = propose(i, req, prompt, legal)
        if code not in legal:
            raise ValueError("Invalid or repeated revision")
        saved = None if existing is None else existing["observations"][i]
        if saved is not None and (saved["code"] != code or not isinstance(saved["cases"], dict)):
            raise ValueError("Different move in placement history")
        results = retrofit.simulate(
            {},
            request,
            code,
            retrofit.STOCK,
            True,
            existing=None if saved is None else saved["cases"],
        )
        seen.append(stress_reading(brief, code, results))
        log.append(dict(code=code, cases=results))
        codes.append(code)
    best = max(range(5), key=lambda k: seen[k]["robust"])
    history = dict(reference=trial, observations=log)
    if existing is not None and history != existing:
        raise ValueError("Changed screening data")
    return dict(request, action=codes[best]), seen, history, log[best]["cases"]


def driver(path, session=None):
    """Save or re-read the five observed field distributions with their original menus."""
    chosen = {}

    def propose(i, req, prompt, legal):
        role = "revision" if i else "placement"
        file = path / f"call-{i + 1}.json"
        if session is None:
            record = replay.Recorded.open(file, "drive", req)
        else:
            from nanollm.session import FOLDERS

            record = replay.record(
                session[role],
                "drive",
                req,
                prompt,
                [legal],
                session.root / FOLDERS[role] / "designer.json",
                file,
            )
        identity = (
            record.data["model"],
            record.data["revision"],
            record.data["adapter_sha256"],
            record.data["weights_sha256"],
        )
        if identity[:2] != chosen.setdefault("base", identity[:2]) or identity != chosen.setdefault(
            role, identity
        ):
            raise ValueError("Changed model during an episode")
        return record.predict(prompt, legal)["moves"][0]

    return propose


def files(root):
    return {
        name: digest(root / name)
        for name in (
            "brief.json",
            "request.json",
            "history.json",
            "machine/pair.json",
            *(f"recordings/call-{i}.json" for i in range(1, 6)),
            "recordings/fields.json",
        )
    }


def check(root):
    """Recover all decisions, physics gates and coordinates using the saved measurements."""
    brief = spec(transfer.read(root / "brief.json"))
    recipe = transfer.read(root / "design.json")
    recordings = root / "recordings"
    machine = root / "machine"
    if (
        recipe["version"] != VERSION
        or recipe["cad"] != digest(parts.REFERENCE)
        or recipe["files"] != files(root)
        or digest(recordings / "fields.json") != digest(machine / "fields.json")
    ):
        raise ValueError("Changed installation or recording")
    row, feedback, _, incumbent = steps(
        brief, driver(recordings), existing=transfer.read(root / "history.json")
    )
    pair, _, _ = installed.check(machine)
    result = installed.describe(machine)
    source = pair["source"]
    first = transfer.read(recordings / "call-1.json")["observations"]
    fields = transfer.read(recordings / "fields.json")["observations"]
    if (
        row != transfer.read(root / "request.json")
        or row != source["request"]
        or source["mode"] != "incumbent"
        or source["budget"] != 4
        or recipe["feedback"] != feedback
        or recipe["result"] != result
        or transfer.read(machine / "trials.json")["reference"] != incumbent
        or any(first[k] != fields[k] for k in ("model", "revision"))
    ):
        raise ValueError("Broken link between revisions and the selected assembly")
    return recipe


def build(brief, output, *, session=None, recorded=None, workers=2):
    if output.exists():
        raise FileExistsError("Choose a fresh project folder")
    if (session is None) == (recorded is None) or not 1 <= workers <= 3:
        raise ValueError("Use one designer or recording and 1–3 workers")
    b = spec(brief)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "run"
        calls = root / "recordings"
        calls.mkdir(parents=True)
        atomic_json(root / "brief.json", asdict(b))
        if recorded is not None:
            for i in range(1, 6):
                name = f"call-{i}.json"
                shutil.copyfile(recorded / name, calls / name)
        row, feedback, history, incumbent = steps(b, driver(calls, session))
        atomic_json(root / "history.json", history)
        atomic_json(root / "request.json", row)
        kwargs = {}
        adapter = None
        if session is not None:
            from nanollm.session import FOLDERS

            adapter = session.root / FOLDERS["assembly"]
            kwargs["designer"] = session["assembly"]
        args = SimpleNamespace(
            request=root / "request.json",
            dest=root / "machine",
            cuts=None,
            workers=workers,
            budget=4,
            adapter=adapter,
            recorded=None if recorded is None else recorded / "fields.json",
        )
        result = installed.run(args, incumbent=incumbent, **kwargs)
        shutil.copyfile(root / "machine/fields.json", calls / "fields.json")
        atomic_json(
            root / "design.json",
            dict(
                version=VERSION,
                cad=digest(parts.REFERENCE),
                feedback=feedback,
                result=result,
                files=files(root),
            ),
        )
        report = check(root)
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    return report


def configure(parser):
    parser.add_argument("brief", type=Path, help="Moving drive grid in JSON")
    parser.add_argument("dest", type=Path, help="New folder for the trajectory and design record")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--models", type=Path, help="Placement, revision and assembly adapter root")
    source.add_argument("--recorded", type=Path, help="Replay all six model predictions on CPU")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    return parser


def run(args):
    data = transfer.read(args.brief)
    if isinstance(data, dict) and set(data) == {"brief"}:
        data = data["brief"]
    spec(data)
    if args.dest.exists():
        raise FileExistsError("Choose a fresh project folder")
    if args.models is not None:
        from nanollm.session import DesignSession

        with DesignSession(args.models) as session:
            result = build(data, args.dest, session=session, workers=args.workers)
    else:
        result = build(data, args.dest, recorded=args.recorded, workers=args.workers)
    print(json.dumps(dict(feedback=result["feedback"], result=result["result"]), indent=2))
