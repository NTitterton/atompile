"""Try one replacement after the measured draft. No test table enters the decision."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile import rebuild_choices as choices
from atompile import rebuild_game as game
from atompile import rebuild_results as results
from atompile import resources, shim_game, shim_lookup, tables
from atompile.fetch import atomic_json, digest
from nanollm.rival import command, session, steady

from . import drive_replay
from . import tooth_rows as rows

TRAINED_RULES = tuple(k for k in game.METHODS if k != "always_a")


def worker():
    """Freshly compiled simulator in its own temporary working directory."""
    session.configure()
    with ThreadPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        for q in sys.stdin:
            machine, site = drive_replay.request(json.loads(q))
            record = rows.evaluate(pool, machine, site, session.MODE)
            print(json.dumps(record, allow_nan=False), flush=True)


@contextmanager
def simulator(workers):
    if type(workers) is not int or workers not in range(1, 5):
        raise ValueError("Use between one and four simulator workers")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        steady.prepare(work)
        module = "from nanollm.workshop.rebuild_live import worker"
        code = f"import sys; sys.path.insert(0,'.'); {module}; worker()"
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", "-c", code, str(workers)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=work,
            env=dict(
                os.environ,
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1",
                MKL_NUM_THREADS="1",
            ),
        ) as proc:

            def measure(request):
                proc.stdin.write(json.dumps(request, allow_nan=False) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("Rebuild simulator exited during a measurement")
                return json.loads(line)

            try:
                yield measure
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.returncode:
                raise RuntimeError("The simulator could not close cleanly")


def bits(record):
    if set(record) != set(rows.DRIVES) or any(len(v) != 4 for v in record.values()):
        raise ValueError("Expected four starts on each drive")
    out = [t["admissible"] for k in rows.DRIVES for t in record[k]]
    if any(type(x) is not bool for x in out):
        raise ValueError("Expected measured pass flags")
    return list(map(int, out))


def session_record(site, measure, decide):
    """The proposer has access to copies of installation fields and first verdicts only."""
    initial = game.request(site, "start")
    runs = {"start": measure(initial)}
    feedback = bits(runs["start"])
    choice = None
    draft = dict(request=initial, feedback=feedback, prompt=game.prompt(site, feedback))
    args = ()
    if not all(feedback):
        choice = decide(deepcopy(site), feedback.copy())
        letter = choice["proposal"]
        if letter not in game.MOVES[1:]:
            raise ValueError("Expected one Rebuild retry")
        runs[letter] = measure(game.request(site, letter))
        args = (letter, bits(runs[letter]))
    final = choices.resolve(site, feedback, *args)
    if len(runs) * 8 != final["launches"]:
        raise ValueError("Different deployment budget")
    return dict(
        format="nanollm-rebuild-session-v1",
        mode=dict(session.MODE),
        cases=list(shim_game.CASES),
        drives=list(shim_game.STARTS),
        opening=draft,
        decision=choice,
        deployment=final,
        measurements=runs,
    )


def configure(p):
    p.add_argument("dest", type=Path, help="New folder for machine requests and simulation results")
    origin = p.add_mutually_exclusive_group(required=True)
    origin.add_argument(
        "--demo", action="store_true", help="Use a working example of measured mounting errors"
    )
    origin.add_argument(
        "--input",
        type=Path,
        help="Physical installation JSON or an existing drives request. Use just its operating conditions.",
    )
    policy = p.add_mutually_exclusive_group()
    policy.add_argument(
        "--policy", choices=results.PLAYERS, help="Offer a retry if needed, default always_a"
    )
    policy.add_argument(
        "--letter", choices=game.MOVES[1:], help="Offer your own A to F replacement"
    )
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument(
        "--tables", type=Path, help="Parent of the rebuild directory for training-based rules"
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch only the training games for a rule (10 MB limit)",
    )
    p.add_argument("--weights", type=Path, help="Unpacked Rebuild Players, for GPT-OSS policies")
    p.add_argument("--model-sha256", help="Trusted digest of the Rebuild Players manifest")
    p.add_argument("--checkpoints", type=Path, help="Folder containing the GPT-OSS checkpoint")
    p.add_argument("--seed", type=int, choices=results.SEEDS, help="Adapter seed, default first")
    p.add_argument(
        "--guard-service",
        action="store_true",
        help="Monitor the shared inference service while running a model",
    )


def strategy(args):
    policy = args.policy or "always_a"
    if policy not in TRAINED_RULES and (args.tables or args.download):
        raise ValueError("Only fixed, neighbors and feedback use training tables")
    if policy not in results.MODELS and any(
        [args.weights, args.model_sha256, args.checkpoints, args.seed, args.guard_service]
    ):
        raise ValueError("Only GPT-OSS policies accept model options")
    if policy == "base" and args.seed is not None:
        raise ValueError("The frozen base has no adapter seed")
    if args.letter:
        return lambda x, b: dict(policy="manual", proposal=args.letter)
    if policy == "always_a":
        return lambda x, b: dict(policy=policy, proposal="A")
    if policy in TRAINED_RULES:
        root = args.tables or tables.DEFAULT
        if args.download:
            tables.obtain("rebuild", tables=(("games", "train"),), out=root, limit_mb=10)
        path = root / "rebuild"
        if not (path / "manifest.json").is_file():
            raise ValueError("Supply the Rebuild games/train table or use --download")
        rules = game.Rules(game.training(path))

        def propose(site, feedback):
            j, indices = rules.propose(site, feedback, policy)
            return dict(
                policy=policy,
                proposal=game.MOVES[j + 1],
                training=digest(path / "manifest.json"),
                neighbors=[] if indices is None else [rules.ids[i] for i in indices],
            )

        return propose
    if policy not in results.MODELS or args.weights is None or args.checkpoints is None:
        raise ValueError("Choose a model policy with --weights and --checkpoints")

    def predict(site, feedback):
        from . import rebuild_player

        seed = None if policy == "base" else args.seed or results.SEEDS[0]
        return rebuild_player.predict(
            site,
            feedback,
            policy,
            seed,
            args.weights,
            args.checkpoints,
            sha256=args.model_sha256,
            guard=args.guard_service,
        )

    return predict


def save(dest, record):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new output folder")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "result"
        atomic_json(out / "session.json", record)
        atomic_json(out / "draft.json", record["opening"]["request"])
        choice = record["decision"]
        if choice is not None:
            x = dict(zip(game.AXES, record["opening"]["request"]["normalized"], strict=True))
            atomic_json(out / "alternative.json", game.request(x, choice["proposal"]))
        atomic_json(out / "request.json", record["deployment"]["request"])
        shutil.copyfile(resources.MOORE_NOTICE, out / resources.MOORE_NOTICE.name)
        out.rename(dest)


def run(args):
    if args.dest.exists() or args.dest.is_symlink():
        raise FileExistsError("Choose a new output folder")
    x = shim_lookup.installation(shim_lookup.DEMO if args.demo else command.read(args.input))
    decide = strategy(args)
    with simulator(args.workers) as measure:
        record = session_record(x, measure, decide)
    save(args.dest, record)
    final = record["deployment"]
    print(final["launches"], "starts at 20 fs over 16 pitches")
    for letter, results_by_drive in record["measurements"].items():
        passed = bits(results_by_drive)
        print(
            f"{letter:6} speed",
            "".join(map(str, passed[:4])),
            "torque",
            "".join(map(str, passed[4:])),
            f"score {choices.result(passed)['score']:.4f}",
        )
    print("Installed", final["installed"])
    print(
        "Replay the installed machine at 5 fs with nanollm drives and --request",
        args.dest / "request.json",
    )
