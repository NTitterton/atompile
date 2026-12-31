"""Choose a shaft placement for a stock S8–S16 drive on a measured AtomPile grid."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from atompile.fetch import atomic_json, digest

from . import demo

GRID = Path("examples/drive/placement.npz")
STOCK = Path("examples/recordings/drive.json")
MODELS = Path("configs/models.json")
PINS = {
    STOCK: "f4f9f3ae09abf9b4ad55d6856184dd8d25de9dd4bab04dba3771e03aabb80933",
    MODELS: "14db95c0dc7a8b51d010f8601834f6312de1b5b4d639cef9a1dc8b85dfc9080d",
    GRID: "b612d884f6c6180d2099d95bb67975c2cc748a4f57c44f4a6b9908b3cbc387f9",
}
MESH = "S8-S16"


def configure(command):
    p = command("place", "Test an S8–S16 shaft placement with a recorded, live or manual proposal")
    p.add_argument(
        "dest", type=Path, help="New directory for the design and 36 conditions per attempt"
    )
    p.add_argument(
        "--budget", type=int, choices=range(1, 6), default=1, help="Test the top N model proposals"
    )
    p.add_argument(
        "--compare-all",
        action="store_true",
        help="After selection, compare all 75 legal placements in menu.json",
    )
    choose = p.add_mutually_exclusive_group()
    choose.add_argument("--opening", help="One manual code XYZ, with X and Y in 0–4 and Z in 0–2")
    choose.add_argument(
        "--adapter", type=Path, help="Local GPT-OSS placement adapter for live GPU inference"
    )
    p.add_argument(
        "--stream-experts",
        action="store_true",
        help="Read GPT-OSS experts one layer at a time for a live placement on Linux/CUDA",
    )
    p.add_argument(
        "--checkpoints",
        type=Path,
        help="Directory containing gpt-oss/REVISION (default .local/checkpoints)",
    )
    p.add_argument("--brief", type=Path, help="Changed S8–S16 brief for a live or manual proposal")
    p.add_argument(
        "--no-xyz", action="store_true", help="Skip seating the CAD parts, no C compiler needed"
    )


def check(spec):
    from .posttrain.moving_arena import MovingBrief

    if not isinstance(spec, dict):
        raise ValueError("Expected an S8–S16 drive brief")
    if any(
        type(x) is not (str if k in {"mesh", "goal", "trial"} else int) for k, x in spec.items()
    ):
        raise ValueError("Expected integer drive settings and text mesh, goal and trial")
    if spec.get("mesh") != MESH:
        raise ValueError("The bundled placement grid covers S8-S16")
    try:
        return MovingBrief(**spec)
    except TypeError as exc:
        raise ValueError("Missing or unknown moving drive settings") from exc


def table(path):
    import numpy as np

    from .gears.kinetic import SHAPE, Motions
    from .gears.moving import METRICS

    if digest(path) != PINS[GRID]:
        raise ValueError("Changed placement grid")
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)
    if set(values) != set(METRICS) | {"completion", "steps", "state"} or any(
        x.shape != SHAPE for x in values.values()
    ):
        raise ValueError("Incomplete placement grid")
    return Motions(MESH, values)


def details(brief, motions, game, attempts):
    """Keep failures and missing readings visible, including the worst condition."""
    import math

    from .gears.kinetic import OFFSETS, STATES, assess
    from .gears.moving import LOADS, SPEEDS
    from .gears.surface import AXIAL, CLOCKS
    from .posttrain.arena import grid_for
    from .posttrain.moving_arena import CENTER

    span = grid_for(brief.mesh).span
    values = brief.outcomes(motions)
    valid = assess(values, brief.support, brief.goal)[2]
    trials = {}
    for attempt in attempts:
        code = attempt["code"]
        i = game.actions.index(code)
        x, y, k = brief.point(code)
        cases = []
        for j, (dx, dy, dl, ds) in enumerate(OFFSETS.T):
            readings = {a: b[i, j].item() for a, b in values.items()}
            status = STATES[readings.pop("state")]
            cases.append(
                dict(
                    nominal=j == CENTER,
                    span_angstrom=float(span[x + dx]),
                    axial_angstrom=float(AXIAL[y + dy]),
                    clock=CLOCKS[k],
                    load_pn_nm=LOADS[LOADS.index(brief.load) + dl],
                    pitch_ps=SPEEDS[SPEEDS.index(brief.pitch) ^ ds],
                    status=status,
                    accurate=bool(valid[i, j]),
                    passed=bool(game.feasible[i, j]),
                    score=float(game.scenario[i, j]),
                    **{a: b if math.isfinite(b) else None for a, b in readings.items()},
                )
            )
        trials[code] = cases
    return trials


def comparison(brief, game, report):
    """Inspect the menu only after freezing the policy's submitted actions."""
    listed = {a["code"]: i + 1 for i, a in enumerate(report["attempts"])}
    scores = game.robust
    entries = []
    for i, code in enumerate(game.actions):
        entries.append(
            dict(
                code=code,
                placement=brief.physical(code),
                proposal=listed.get(code),
                nominal_pass=bool(game.feasible[i, game.center]),
                passed=int(game.feasible[i].sum()),
                total=int(game.feasible.shape[1]),
                utility=float(scores[i]),
            )
        )
    entries.sort(key=lambda row: -row["utility"])
    best_count = max(row["passed"] for row in entries)
    return dict(
        selected=report["best"],
        selected_rank=next(i + 1 for i, a in enumerate(entries) if a["code"] == report["best"]),
        best_utility=entries[0]["code"],
        most_passed=[a["code"] for a in entries if a["passed"] == best_count],
        nominal=sum(a["nominal_pass"] for a in entries),
        all_conditions=sum(a["passed"] == a["total"] for a in entries),
        placements=entries,
    )


def worker(spec, budget, opening, adapter, xyz, compare_all, stream_experts=False):
    from .replay import Recorded
    from .search.design import save_result
    from .search.env import Episode, Request, feedback, measurements

    brief = check(spec)
    motions = table(GRID)
    ex = brief.example(motions)
    game = brief.payoffs(motions)
    request = Request.from_example(ex)
    rows = measurements(game)
    episode = Episode(request, lambda a: feedback(rows[game.actions.index(a)]), budget)
    predictions = None
    source = dict(language=None, editor=None, manual=opening)
    if opening is not None:
        mode = "manual"
        actions = [opening]
    else:
        if adapter is None:
            mode = "recorded"
            policy = Recorded.open(STOCK, "drive", spec)
            source.update(language=policy.data["adapter_sha256"], recorded=digest(STOCK))
        else:
            mode = "live"
            from .posttrain.inference import Designer

            policy = Designer.open(Path(adapter), stream_experts=stream_experts)
            source["language"] = digest(Path(adapter) / "designer.json")
        predictions = policy.predict(request.prompt, request.actions, keep=budget)
        if stream_experts:
            import torch

            print(
                "Streamed experts. Peak Torch allocation in bytes",
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
        actions = predictions["moves"]
    for code in actions:
        episode.step(code)
    if not episode.state.done:
        raise ValueError("Incomplete proposal list")
    dest = Path("design")
    report = save_result(dest, episode.state, ex, predictions, source, xyz=xyz)
    if compare_all:
        atomic_json(dest / "menu.json", comparison(brief, game, report))
    trials = details(brief, motions, game, report["attempts"])
    shutil.copyfile(demo.NOTICE, dest / demo.NOTICE.name)
    atomic_json(
        dest / "conditions.json",
        dict(
            mode=mode,
            **({"expert_loading": "streamed"} if stream_experts else {}),
            grid_sha256=PINS[GRID],
            design_sha256=digest(dest / "design.json"),
            source="AtomPile gear_moving/train",
            cad="Tom Moore, Diamond Machine Parts",
            trials=trials,
        ),
    )


def run(args):
    from .posttrain.arena import GEAR_ACTIONS

    dest = args.dest.absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new design directory")
    if args.stream_experts and args.adapter is None:
        raise ValueError("--stream-experts requires --adapter")
    if args.checkpoints is not None and args.adapter is None:
        raise ValueError("--checkpoints requires --adapter")
    if args.opening is not None and (args.opening not in GEAR_ACTIONS or args.budget != 1):
        raise ValueError("Use one legal three-digit placement and --budget 1")
    source = demo.DRIVE_PREVIEW.parents[2]
    for name, expected in PINS.items():
        if digest(source / name) != expected:
            raise ValueError(f"Changed placement input {name}")
    doc = json.loads((args.brief or source / demo.CONDITIONS).read_bytes())
    spec = doc.get("brief", doc) if isinstance(doc, dict) else doc
    check(spec)
    adapter = None
    if args.adapter is not None:
        adapter = str(args.adapter.resolve(strict=True))
        info = json.loads((Path(adapter) / "designer.json").read_bytes())
        if (
            not isinstance(info, dict)
            or not isinstance(info.get("choice"), dict)
            or info["choice"].get("format")
            in {"local-force-v1", "drive-revision-v1", "commission-v1"}
            or info.get("model") != "gpt-oss"
            or info.get("revision")
            != json.loads((source / MODELS).read_bytes())["gpt-oss"]["revision"]
        ):
            raise ValueError("Expected a GPT-OSS placement adapter")
        checkpoints = (args.checkpoints or Path(".local/checkpoints")).resolve()
        if not (checkpoints / "gpt-oss" / info["revision"]).is_dir():
            raise ValueError("Missing local GPT-OSS base weights. Check --checkpoints.")
    elif (
        args.opening is None
        and spec != json.loads((source / STOCK).read_bytes())["observations"]["request"]
    ):
        raise ValueError("A changed brief requires --opening or --adapter")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        work = Path(folder)
        demo.inputs(work, source)
        for name in PINS:
            target = work / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / name, target)
        if adapter:
            (work / ".local").mkdir()
            (work / ".local/checkpoints").symlink_to(checkpoints, target_is_directory=True)
        package = Path(__file__).resolve().parents[1]
        if not args.no_xyz:
            demo.kernels(work)
            package = work
        # A private child keeps the CAD paths and native libraries out of the caller.
        # All CLI values travel as data. Loading weights is always an explicit choice.
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            USE_HUB_KERNELS="0",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
        )
        if not adapter:
            env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(
            [
                sys.executable,
                "-IB",
                "-c",
                "import json,sys;sys.path.insert(0,sys.argv[1]);from nanollm.placement import worker;worker(*json.load(sys.stdin))",
                str(package),
            ],
            cwd=work,
            input=json.dumps(
                [
                    spec,
                    args.budget,
                    args.opening,
                    adapter,
                    not args.no_xyz,
                    args.compare_all,
                    args.stream_experts,
                ]
            ),
            env=env,
            text=True,
            check=True,
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Destination appeared during placement")
        (work / "design").rename(dest)
    report = json.loads((dest / "design.json").read_bytes())
    cond = json.loads((dest / "conditions.json").read_bytes())
    print("S8-S16", cond["mode"], "proposals on the AtomPile two-pitch screen")
    for attempt in report["attempts"]:
        code = attempt["code"]
        cases = cond["trials"][code]
        count = sum(c["passed"] for c in cases)
        print(code, f"{count}/36 passed", f"utility {attempt['utility']:.5f}")
    print("Selected", report["best"], "all constraints satisfied", report["all_conditions_pass"])
    if args.compare_all:
        menu = json.loads((dest / "menu.json").read_bytes())
        best = menu["placements"][0]
        print(
            f"Selected rank {menu['selected_rank']}/75 by utility. Best utility at {best['code']}."
        )
        print(
            f"{menu['nominal']}/75 pass at nominal settings. {menu['all_conditions']}/75 pass all 36 conditions."
        )
        print(
            f"Most conditions passed {max(c['passed'] for c in menu['placements'])}/36 at",
            *menu["most_passed"],
        )
        print(dest / "menu.json")
    print(dest / "design.json")
    print(dest / "conditions.json")
    if not args.no_xyz:
        if "unavailable" in report["structure"]:
            print("No seated XYZ", report["structure"]["unavailable"])
        else:
            print(dest / "design.xyz")
