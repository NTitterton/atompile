"""Let two placement policies make a commitment, then simulate both installations."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile import grade, resources
from atompile.fetch import atomic_json, digest
from nanollm import demo, reference
from nanollm.posttrain.moving_arena import MovingBrief, grid_for

from . import fast_command, kinetic, moving, parts, tandem, turn_trials
from . import turn_arrays as ta
from . import turn_models as models
from .mount_report import verify_trial
from .surface import CLOCKS, Grid

CAD = {
    **demo.PARTS,
    "P6": "60f0c22e5ffc82a91576f576a8e2b4ae1edf0ee4123d30a06aac9038605d6c99",
    "B8": "512acb996dea8d5388b26c31b3eca2d40e4a439b73ee48af56f926e4267a78af",
    "H16": "7028ff1fc279b4c494dd320ed2275a59f9bb82c7d41a258ff9e9c9ff2f05d5d0",
    "S32": "96a61d50ff8ba5564e97bb68c59f28cb874abedab89f82a105d51698cdacf4a0",
}
EXAMPLE = resources.DRIVE_PREVIEW.parent.parent / "briefs/placement.json"
TESTS = "94d2c40356f0b0bb60086b6365bab480ddd4ec2eed3303929104bca6b979463d"
RECIPES = Path("configs/robust.json")


def read_cad(path, key):
    with gzip.open(path, "rb") as stream:
        raw = stream.read(4_000_000)
    if hashlib.sha256(raw).hexdigest() != CAD[key]:
        raise ValueError("Unexpected CAD contents")
    return raw


def setup(folder, mesh):
    path = folder / parts.REFERENCE
    path.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(path, reference.REFERENCE, compression="zstd") as writer:
        for key in sorted(set(mesh.split("-"))):
            data = read_cad(resources.DRIVE_PREVIEW.with_name(f"{key}.mmp.gz"), key)
            row = reference.parse_mmp(data, parts.PARTS[key][0])
            writer.write_table(
                pa.Table.from_pylist([dict(row, also_in=[])], schema=reference.REFERENCE)
            )
    if digest(resources.MOORE_NOTICE) != demo.FILES[demo.NOTICE]:
        raise ValueError("Missing or different CAD notice")
    src = resources.DRIVE_PREVIEW.parents[2] / RECIPES
    if digest(src) != TESTS:
        raise ValueError("Wrong operating conditions")
    (folder / RECIPES).parent.mkdir(exist_ok=True)
    shutil.copyfile(src, folder / RECIPES)


def request(raw):
    data = grade._load(raw)
    if (
        not isinstance(data, dict)
        or type(data.get("mesh")) is not str
        or type(data.get("goal")) is not str
        or data.get("trial", "220") != "220"
        or any(type(v) is not int for k, v in data.items() if k not in ("mesh", "goal", "trial"))
    ):
        raise ValueError("Expected a placement brief with integer parameters and trial 220")
    try:
        return MovingBrief(**data)
    except (ValueError, TypeError, KeyError) as ex:
        raise ValueError("Invalid placement or unknown gear pair") from ex


def center(brief):
    """Only the two-pitch reading available to both players before commitment."""
    i, j, k = brief.point("220")
    grid = Grid(grid_for(brief.mesh).mesh, CLOCKS[k])
    (row,) = moving.play_location(grid, i, j, loads=(brief.load,), speeds=(brief.pitch,))
    trial = {**row, "state": kinetic.STATES.index(row["status"])}
    trial.setdefault("delivery_fraction", np.nan)
    return brief.prompt(trial)


def replay_key(spec):
    """Use the same policy names as replay. An optional @seed selects one member."""
    from . import motion_language, turn_head

    if not isinstance(spec, str):
        raise ValueError("Use a policy name or a three-digit code")
    key, marker, value = spec.partition("@")
    names = {k for group in turn_head.GROUPS.values() for k in group}
    if key not in names | {"base"} | motion_language.POLICIES.keys():
        return None
    if marker and (key == "base" or value not in {str(s) for s in turn_head.SEEDS}):
        raise ValueError("Choose a trained seed for replay")
    return key, int(value) if marker else None


def indexed(index, players, *, observation=None):
    from . import turn_exam, turn_head

    if type(index) is not int or not 1 <= index <= ta.SIZES["test"]:
        raise ValueError("Use a request number from 1 to 960")
    if observation is not None and index != 1:
        raise ValueError("Expected a single recorded example")
    rows = turn_exam.questions() if observation is None else [observation.row]
    q = rows[index - 1]
    choices = {}
    for spec in sorted(players):
        key = replay_key(spec)
        if key is None:
            continue
        policy, seed = key
        chosen, answers = turn_head.replay(
            rows, policy, None, seed, 1.0, index, 1, observation=observation
        )
        choice = chosen.pop("ranked")[0]
        if (
            chosen.pop("prompt") != q["prompt"]
            or chosen["id"] != q["id"]
            or choice["code"] != answers[q["id"]]
        ):
            raise ValueError("Different request or move on replay")
        choices[spec] = dict(
            source=spec,
            code=choice["code"],
            proposal_probability=choice["probability"],
            replay=chosen,
        )
    return q["details"], dict(
        index=index if observation is None else None,
        id=q["id"],
        prompt=q["prompt"],
        players=choices,
    )


def check_prompt(record, text):
    """No cached language state may be used for a changed central observation."""
    if record is not None and (text != record["prompt"] or ta.fingerprint(text) != record["id"]):
        raise ValueError("Recomputed request differs from the recorded prompt")


def player(spec):
    """Accept a manual action or a policy, optionally with a five-proposal decision rule."""
    if (
        replay_key(spec) is not None
        or spec in ta.CODES
        or spec in fast_command.SCREENS
        or models.is_probe(spec)
    ):
        return spec, None
    name, sep, rule = spec.partition("+")
    if name not in models.PLAYERS or (sep and rule not in ("league", "mean", "screen")):
        raise ValueError(
            "Give a three-character code or a trained policy with optional +league, +mean or +screen"
        )
    return name, rule or None


def model_view(text):
    """Represent an unavailable center result with the same empty feature vector as training."""
    for status in ("blocked", "slipped", "unseated", "unresolved", "unresolved work balance"):
        field = f"Trial 220 at nominal settings {status}."
        if field in text:
            return text.replace(field, "Trial 220 at nominal settings collision.")
    return text


def commit(brief, text, spec, bench):
    name, rule = player(spec)
    if name in ta.CODES:
        code = name
        info = dict(source="manual")
    elif name in fast_command.SCREENS:
        row = fast_command.rank(fast_command.Mounting.read(brief), top=1, method=name)["ranked"][0]
        code = row["code"]
        info = dict(
            source=name,
            estimates=fast_command.SCREENS[name][1],
            estimated_delivery=row["estimated_delivery"],
            estimated_passes=row["estimated_passes"],
        )
    elif models.is_probe(name):
        encoded = model_view(text)
        fixed = name.endswith("-fixed")
        code, inputs = turn_trials.probe(bench, encoded, models.probe(name), fixed=fixed)
        _, pin = models.probe_spec(name)
        info = dict(
            source=name,
            sha256=pin,
            center_masked=encoded != text,
            order=list(inputs),
            probes=inputs,
            fixed=fixed,
        )
    else:
        encoded = model_view(text)
        decision = models.design(encoded, name, limit=5 if rule else 1)
        info = dict(source=name, sha256=decision["sha256"], center_masked=encoded != text)
        ranked = {p["code"]: p["probability"] for p in decision["ranked"]}
        if name in models.FAST_POLICIES:
            info["estimates"] = fast_command.PIN
        if name in models.FIELD_POLICIES:
            info["contact_sha256"] = models.FIELD_SHA
        if rule:
            if rule == "screen":
                from . import cycle_models

                selector = cycle_models.load(rule)
                info["selector_sha256"] = cycle_models.POLICIES[rule]
            else:
                selector = rule
            code, inputs = turn_trials.shortlist(bench, list(ranked), selector)
            info.update(selector=rule, order=list(ranked), probes=inputs)
        else:
            code = next(iter(ranked))
        info["proposal_probability"] = ranked[code]
    return dict(**info, code=code, mount=brief.physical(code))


def scenarios(brief, recipe, *, refined):
    if tuple(recipe["cases"]) != ta.CASES or recipe["dt_ps"] != [0.005, 0.0025]:
        raise ValueError("Different stress suite")
    for dt in recipe["dt_ps"][: 1 + refined]:
        for name, values in recipe["cases"].items():
            case = dict(start=0, **values)
            if "load_multiplier" in case:
                case["load_pn_nm"] = brief.load * case.pop("load_multiplier")
            yield dt, name, case


def failures(row, brief):
    if row["status"] != "completed":
        return [row["status"]]
    bad = []
    if not row["accurate"]:
        bad.append("work_balance")
    if row["min_r_over_sigma"] < 0.68:
        bad.append("clearance")
    if row["peak_reaction_nn"] > brief.support:
        bad.append("support")
    if abs(row["ratio_fraction"] - 1) > 0.05:
        bad.append("ratio")
    if row["peak_phase_teeth"] > 0.30:
        bad.append("phase")
    return bad


def motion(mesh, brief, code, dt, case):
    p = brief.physical(code)
    mount = tandem.Mount(p["span_angstrom"], p["axial_angstrom"], p["clock"])
    pitches = math.lcm(mesh.driver.teeth, mesh.follower.teeth)
    result = tandem.evaluate(mesh, mount, brief, case, pitches=pitches, dt=dt)
    verify_trial(
        result,
        [0, 0, mount.span, mount.axial, mount.clock],
        case,
        dict(dt=dt, pitches=pitches),
        asdict(brief),
        follower_teeth=mesh.follower.teeth,
    )
    failed = failures(result, brief)
    if bool(failed) == result["admissible"]:
        raise ValueError("Acceptance checks differ")
    return dict(**result, failed=failed, credit=result["delivery_fraction"] if not failed else 0.0)


def structure(folder, mesh, row):
    """Export the loaded pose, including the original intra-rotor bond graph."""
    if row["status"] == "unseated":
        return None
    xyz = folder / "pose.xyz"
    graph = folder / "pose.npz"
    pose = mesh.poses(
        0, row["clock"] + row["initial_phase_teeth"], row["span_angstrom"], row["axial_angstrom"]
    )
    a, b = mesh.place(pose)
    z = np.r_[a.numbers, b.numbers]
    points = np.vstack([a.xyz, b.xyz])
    bonds = np.vstack([mesh.driver.bonds, mesh.follower.bonds + len(a)])
    if not np.isfinite(points).all() or bonds.min() < 0 or bonds.max() >= len(z):
        raise ValueError("Corrupt atom graph")
    with xyz.open("x", encoding="utf8") as out:
        print(len(z), file=out)
        print(
            f"{mesh.key} nominal loaded pose in angstroms, first {len(a)} sites on driver", file=out
        )
        for number, (x, y, h) in zip(z, points, strict=True):
            symbol = {1: "H", 6: "C"}[number]
            print(f"{symbol} {x:.9f} {y:.9f} {h:.9f}", file=out)
    np.savez_compressed(
        graph,
        atomic_numbers=z,
        positions_angstrom=points,
        bonds=bonds,
        driver_count=np.asarray(len(a)),
        pose=pose,
    )
    return dict(
        atoms=len(z),
        driver_count=len(a),
        bonds=len(bonds),
        xyz_sha256=digest(xyz),
        npz_sha256=digest(graph),
    )


def grade_pair(pair, results, dt):
    cases = {}
    values = []
    for move in pair:
        key = move["code"]
        trials = {c: results[key, dt, c] for c in ta.CASES}
        delivery = np.array([t["credit"] for t in trials.values()])
        cases[key] = dict(
            passes=sum(t["admissible"] for t in trials.values()),
            mean=float(delivery.mean()),
            utility=float(ta.utility(delivery)),
            trials=trials,
        )
        values.append(delivery)
    return dict(dt_ps=dt, placements=cases, left_reward=float(ta.duel(*values)))


def launch(raw, left, right, workers, refined, record=None):
    """Private worker entered only in a temporary build with its own CAD and binaries."""
    brief = request(raw)
    mesh = grid_for(brief.mesh).mesh
    text = center(brief)
    check_prompt(record, text)
    bench = turn_trials.Bench(brief, workers=workers)

    def choose(spec):
        if replay_key(spec) is None:
            return commit(brief, text, spec, bench)
        row = record["players"][spec]
        if (
            row["source"] != spec
            or row["code"] not in ta.CODES
            or row["replay"]["id"] != record["id"]
        ):
            raise ValueError("Mismatched replay entry")
        return dict(row, mount=brief.physical(row["code"]))

    pair = tuple(choose(p) for p in (left, right))
    codes = list(dict.fromkeys(p["code"] for p in pair))
    tests = list(scenarios(brief, json.loads(RECIPES.read_bytes()), refined=refined))
    queue = {(code, dt, name): case for code in codes for dt, name, case in tests}

    def run(key):
        code, dt, _ = key
        return motion(mesh, brief, code, dt, queue[key])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(queue, pool.map(run, queue), strict=True))
    out = Path("results")
    out.mkdir()
    states = {}
    for code in codes:
        dest = out / code
        dest.mkdir()
        states[code] = structure(dest, mesh, results[code, 0.005, "nominal"])
    measurements = [grade_pair(pair, results, dt) for dt in dict.fromkeys(t[0] for t in tests)]
    atomic_json(
        out / "result.json",
        dict(
            prompt=text,
            id=ta.fingerprint(text),
            **({"index": record["index"]} if record is not None else {}),
            brief=asdict(brief),
            source=reference.REVISION,
            cad={k: CAD[k] for k in brief.mesh.split("-")},
            stress_sha256=TESTS,
            left=pair[0],
            right=pair[1],
            geometry=states,
            trajectories=len(queue),
            short_trials=1 + 36 * len(bench),
            measurements=measurements,
        ),
    )


def simulate(
    out,
    *,
    path=None,
    index=None,
    state=None,
    left="short-league",
    right="220",
    workers=2,
    refined=False,
):
    """Run the same physics on a new installation, even from a read-only wheel."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError("Use a new output directory")
    if type(workers) is not int or not 1 <= workers <= 4 or type(refined) is not bool:
        raise ValueError("Use one to four workers and a boolean refinement flag")
    names = {player(v)[0] for v in (left, right)}
    record = None
    if sum(v is not None for v in (path, index, state)) > 1:
        raise ValueError("Use one recorded request or a new brief")
    if state is not None:
        from . import turn_state

        raw, record = indexed(1, names, observation=turn_state.read(state))
    elif index is not None:
        raw, record = indexed(index, names)
    else:
        if any(replay_key(p) is not None for p in names):
            raise ValueError("A saved GPT-OSS state requires --index or --state")
        path = EXAMPLE if path is None else Path(path)
        if path.stat().st_size > 8192:
            raise ValueError("Expected a brief under 8 KiB")
        raw = path.read_text(encoding="utf8")
    brief = request(raw)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        setup(work, brief.mesh)
        demo.kernels(work)
        if any(player(s)[1] == "screen" for s in (left, right)):
            from . import cycle_models

            source = cycle_models.path("screen")
            if digest(source) != cycle_models.POLICIES["screen"]:
                raise ValueError("Different five-way selector")
            (work / "weights").mkdir(exist_ok=True)
            shutil.copyfile(source, work / "weights" / source.name)
        screens = names & fast_command.SCREENS.keys()
        if names & models.FAST_POLICIES.keys():
            screens.add("interpolated")
        for method in screens:
            table, pin = fast_command.SCREENS[method]
            if digest(table) != pin:
                raise ValueError("Different motion estimates")
            dest = work / "examples" / "drive"
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(table, dest / table.name)
        if names & models.FIELD_POLICIES.keys():
            source = models.FIELD_PATH
            if digest(source) != models.FIELD_SHA:
                raise ValueError("Different contact table")
            dest = work / "examples" / "drive"
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest / source.name)
        for name in names:
            if models.is_probe(name):
                source, pin = models.probe_spec(name)
                if digest(source) != pin:
                    raise ValueError("Different five-proposal player")
                (work / "weights").mkdir(exist_ok=True)
                shutil.copyfile(source, work / "weights" / source.name)
        for name in names & models.PLAYERS.keys():
            source = models.path(name)
            if digest(source) != models.PLAYERS[name]:
                raise ValueError("Different policy file")
            (work / "weights").mkdir(exist_ok=True)
            shutil.copyfile(source, work / "weights" / source.name)
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import sys,json\nsys.path.insert(0,'.')\nfrom nanollm.gears.turn_live import launch\nlaunch(*json.load(sys.stdin))",
            ],
            cwd=work,
            input=json.dumps([raw, left, right, workers, refined, record]),
            text=True,
            check=True,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
            },
        )
        built = work / "results"
        data = json.loads((built / "result.json").read_bytes())
        shutil.copyfile(resources.MOORE_NOTICE, built / resources.MOORE_NOTICE.name)
        shutil.copytree(built, out)
    return data
