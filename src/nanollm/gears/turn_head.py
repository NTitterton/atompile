"""Replay output-only GPT-OSS placements on the 960 fixed prompts, without a transformer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load, save_file

from atompile import grade, resources
from atompile.fetch import atomic_json

from . import fast_command, motion_language
from . import turn_arrays as ta
from .coordinate_inputs import parse

STATES = resources.DRIVE_PREVIEW.with_name("turn-states.parquet")
PIN = "0aca4cc938969731de093cbf0f4fa547b89248091b5bcce97a89870c7b8975ad"
REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
VOCAB = 201088
RANK = 64
SEEDS = (617, 1279, 8029)
GROUPS = {
    "short": ("short.sft", "short.league"),
    "scans": ("original.sft", "original.league", "log.sft", "log.league"),
    "cycles": ("full.sft", "full.league", "full.direct", "short.transfer"),
}
WEIGHTS = {
    "cycles": "7394317bfe7d5ab7b7bd3557450e1292fd43c3e98a8c992e2c8c009c3ff7df9a",
    "short": "2318c9eedc7cb8f7fcc669cea8b70e51fe6de9dd96833e22662546e1718e08d7",
    "scans": "35ad4b72eacf9e20ca0ff79e751a29a61dcc050db75847c70327d92305cbeae7",
}
MENU = STATES.with_name("turn-tokens.json")
MAPPING = "1b3e892271ad131bd12447563e279f8e6a67fb548beacebd0222615c2486ed9b"


def source(name):
    return resources.GEAR_LOOKUP.with_name(f"turn-{name}-heads.safetensors")


def checked(path, max_bytes, pin=None):
    f = Path(path)
    if not f.is_file() or f.stat().st_size > max_bytes:
        raise ValueError(f"Expected a compact replay file at {path}")
    raw = f.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if pin is not None and sha != pin:
        raise ValueError("Wrong placement checkpoint")
    return raw, sha


def tokens():
    mapping = grade._load(checked(MENU, 4096, MAPPING)[0])
    ids = np.array([mapping[k] for k in ta.CODES])
    if (
        len(mapping) != ta.N
        or ids.shape != (ta.N,)
        or ids.dtype.kind != "i"
        or ids.min() < 0
        or ids.max() >= VOCAB
        or len(np.unique(ids)) != ta.N
    ):
        raise ValueError("Expected 75 distinct output tokens")
    return ids


def finite(array, shape):
    if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError("Wrong matrix dimensions, precision or values")


@dataclass(frozen=True)
class Head:
    a: np.ndarray
    b: np.ndarray
    scale: float
    training_precision: bool = False

    def __post_init__(self):
        finite(self.a, (RANK, ta.WIDTH))
        finite(self.b, (ta.N, RANK))
        if not 0 < self.scale < 1e6:
            raise ValueError("Expected a positive LoRA scale")

    def logits(self, states, strength, *, double=False):
        """Preserve the trained float32 projection order on the full-turn heads."""
        dtype = np.float32 if self.training_precision and not double else np.float64
        h = np.asarray(states["hidden"], dtype=dtype)
        z = (h @ self.a.T @ self.b.T) * dtype(self.scale * strength)
        return (states["native"] + z).astype(np.float64, copy=False)


def config():
    return dict(
        base_model_name_or_path="openai/gpt-oss-120b",
        revision=REVISION,
        peft_type="LORA",
        task_type="CAUSAL_LM",
        r=RANK,
        lora_alpha=RANK,
        lora_dropout=0.0,
        bias="none",
        inference_mode=True,
        fan_in_fan_out=False,
        target_modules=["lm_head"],
    )


def peft(folder):
    """Load the specific lm_head-only layout exported by this study, never executable code."""
    cfg, _ = checked(Path(folder) / "adapter_config.json", 16384)
    if grade._load(cfg) != config():
        raise ValueError("Expected a rank-64 GPT-OSS-120B placement adapter targeting only lm_head")
    raw, sha = checked(Path(folder) / "adapter_model.safetensors", 54_000_000)
    try:
        weights = load(raw)
    except SafetensorError as exc:
        raise ValueError("Invalid output adapter file") from exc
    names = [f"base_model.model.lm_head.lora_{s}.weight" for s in "AB"]
    if set(weights) != set(names):
        raise ValueError("Expected only two output matrices")
    a, b = [weights[k] for k in names]
    finite(b, (VOCAB, RANK))
    ids = tokens()
    if np.count_nonzero(b) != np.count_nonzero(b[ids]):
        raise ValueError("This adapter changes rows outside the 75-token menu")
    return Head(a, b[ids], 1.0), sha


def unpack(raw, group):
    data = load(raw)
    if set(data) != {"scale", *(f"{arm}.{k}" for arm in GROUPS[group] for k in "AB")}:
        raise ValueError("Unexpected controls")
    scale = data["scale"]
    if scale.shape != (1,) or scale.dtype != np.float64:
        raise ValueError("Invalid feature scale")
    result = {}
    for arm in GROUPS[group]:
        a, b = (data[arm + "." + k] for k in "AB")
        finite(a, (len(SEEDS), RANK, ta.WIDTH))
        finite(b, (len(SEEDS), ta.N, RANK))
        result[arm] = {
            s: Head(a[i], b[i], float(scale[0]), training_precision=group == "cycles")
            for i, s in enumerate(SEEDS)
        }
    return result


def select(policy=None, seed=None, adapter=None, *, controls=None):
    if controls is not None and (adapter is not None or policy in (None, "base")):
        raise ValueError("Choose a named trained policy for an external control file")
    if adapter is not None:
        if policy is not None or seed is not None:
            raise ValueError("Use one adapter on its own")
        model, sha = peft(adapter)
        return [model], sha
    if policy in (None, "base"):
        if seed is not None:
            raise ValueError("The base model has no fine-tuning seed")
        return [], None
    for group, pin in WEIGHTS.items():
        if policy in GROUPS[group]:
            path = source(group)
            if controls is not None:
                path = Path(controls) / path.name
            data, sha = checked(path, 10000000, pin)
            models = unpack(data, group)[policy]
            if seed is None:
                return list(models.values()), sha
            if seed in models:
                return [models[seed]], sha
    raise ValueError("Unknown model or seed")


def probabilities(states, models, strength=1.0, *, double=False):
    """Average conditional action probabilities and separately average legal vocabulary mass."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("Use an adapter strength from zero to one")
    probs = []
    mass = []
    for head in models or [None]:
        z = (
            states["native"].astype(np.float64)
            if head is None
            else head.logits(states, strength, double=double)
        )
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite token scores")
        peak = z.max(-1)
        w = np.exp(z - peak[:, None])
        denom = w.sum(-1)
        probs.append(w / denom[:, None])
        outside = states["other_log_z"] - peak - np.log(denom)
        mass.append(np.exp(-np.logaddexp(outside, 0.0)))
    return np.mean(probs, axis=0), np.mean(mass, axis=0)


def states_for(rows):
    from .turn_exam import parquet

    return ta.unpack("states", parquet(STATES, PIN), [q["id"] for q in rows])


def expand(destination, policy, seed, *, controls=None):
    """Restore one checkpoint with full vocabulary dimensions for PEFT inference."""
    target = Path(destination)
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    if seed not in SEEDS:
        raise ValueError("Expanding an ensemble into one adapter would change its predictions")
    (model,), source_sha = select(policy, seed, controls=controls)
    a = model.a * np.float32(model.scale)
    b = np.zeros((VOCAB, RANK), dtype=np.float32)
    b[tokens()] = model.b
    weights = {
        "base_model.model.lm_head.lora_A.weight": a,
        "base_model.model.lm_head.lora_B.weight": b,
    }
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as root:
        folder = Path(root) / "adapter"
        folder.mkdir()
        save_file(weights, folder / "adapter_model.safetensors")
        atomic_json(folder / "adapter_config.json", config())
        restored, sha = peft(folder)
        if not np.array_equal(a, restored.a) or not np.array_equal(model.b, restored.b):
            raise ValueError("Weights changed during export")
        if target.is_symlink() or target.exists():
            raise FileExistsError(target)
        folder.rename(target)
    return dict(policy=policy, seed=seed, control=source_sha, adapter=sha)


def configure(sub):
    choices = tuple(k for g in WEIGHTS for k in GROUPS[g])
    expand_one = sub.add_parser(
        "expand", help="Convert one compact checkpoint to a GPT-OSS-120B PEFT folder"
    )
    expand_one.add_argument("out", type=Path, help="New output directory")
    expand_one.add_argument("--policy", choices=choices, required=True)
    expand_one.add_argument("--seed", type=int, choices=SEEDS, required=True)
    expand_one.add_argument(
        "--controls",
        type=Path,
        help="Read matching weights from this directory instead of the installed copy",
    )
    p = sub.add_parser(
        "replay", help="Play 960 saved GPT-OSS requests with output adapters or motion estimates"
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--policy",
        choices=("base", *choices, *motion_language.POLICIES),
        help="Use the base or the mean of three trained policies",
    )
    source.add_argument(
        "--adapter", type=Path, help="Full Turns PEFT folder for a single output adapter"
    )
    p.add_argument("--seed", type=int, choices=SEEDS, help="Use one member of a built-in ensemble")
    p.add_argument(
        "--strength", type=float, default=1.0, help="Fraction of the update, from 0 to 1"
    )
    question = p.add_mutually_exclusive_group()
    question.add_argument("--index", type=int, default=1, help="Request number from 1 to 960")
    question.add_argument(
        "--state",
        type=Path,
        help="Reuse one prompt from record_turn_state.py instead of the 960-request exam",
    )
    p.add_argument("--top", type=int, default=3, help="Number of suggestions from 1 to 75")
    p.add_argument("--out", type=Path, help="Also save all 960 top choices for scoring")
    p.add_argument("--json", action="store_true")


def replay(rows, policy, adapter, seed, strength, index, limit, *, observation=None):
    if not 1 <= index <= len(rows) or not 1 <= limit <= ta.N:
        raise ValueError("Invalid request number or number of suggestions")
    if observation is None:
        states = states_for(rows)
    else:
        if len(rows) != 1 or rows[0] != observation.row:
            raise ValueError("The state belongs to a different request")
        states = observation.values
    joint = policy in motion_language.POLICIES
    if joint:
        if adapter is not None or strength != 1.0:
            raise ValueError("Motion policies have no adjustable vocabulary adapter")
        player = motion_language.load(policy, seed)
        probs = player.predict([r["prompt"] for r in rows], hidden=states["hidden"])
        models, sha, mass = [], motion_language.POLICIES[policy], None
    else:
        models, sha = select(policy, seed, adapter)
        if not models and strength != 1.0:
            raise ValueError("Choose an adapter before adjusting the strength")
        probs, mass = probabilities(states, models, strength)
    top = probs.round(10).argmax(-1)
    answers = {r["id"]: ta.CODES[k] for r, k in zip(rows, top, strict=True)}
    i = index - 1
    q = rows[i]
    poses = parse(q["prompt"]).poses
    ranked = []
    for j in np.argsort(-probs[i].round(10), kind="stable")[:limit]:
        d, h, clock = poses[j]
        ranked.append(
            dict(
                code=ta.CODES[j],
                probability=float(probs[i, j]),
                span_angstrom=float(d),
                axial_angstrom=float(h),
                clock=int(clock),
            )
        )
    return dict(
        index=index if observation is None else None,
        id=q["id"],
        prompt=q["prompt"],
        mesh=q["mesh"],
        model="openai/gpt-oss-120b",
        revision=REVISION,
        states=PIN if observation is None else observation.sha256,
        policy="peft" if adapter is not None else policy or "base",
        seed=seed,
        adapters=len(models),
        sha256=sha,
        strength=strength if models else 0.0,
        mean_legal_mass=None if joint else float(mass[i]),
        **({"estimates": fast_command.PIN} if joint else {}),
        ranked=ranked,
    ), answers


def run(args):
    from . import turn_exam

    if args.operation == "expand":
        print(
            json.dumps(expand(args.out, args.policy, args.seed, controls=args.controls), indent=2)
        )
        return

    from . import turn_state

    if args.state and args.out:
        raise ValueError("Save all 960 choices with --out, or inspect one observation with --state")
    observation = turn_state.read(args.state) if args.state else None
    result, answers = replay(
        turn_exam.questions() if observation is None else [observation.row],
        args.policy,
        args.adapter,
        args.seed,
        args.strength,
        args.index,
        args.top,
        observation=observation,
    )
    if args.out:
        turn_exam.save(args.out, answers)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
        return
    print(result["prompt"])
    print()
    print("GPT-OSS-120B · saved final state ·", result["policy"])
    if result["adapters"]:
        print("Adapters", result["adapters"], "  Strength", result["strength"])
    mass = result["mean_legal_mass"]
    if mass is None:
        print("Motion selector on estimated trajectories and the saved prompt state")
    else:
        print(
            "Mean probability assigned to legal tokens",
            f"{mass:.3%}" if mass >= 1e-5 else f"{mass:.4g}",
        )
    print("Code   Conditional probability   Spacing (Å)    Axial (Å)   Tooth offset")
    for r in result["ranked"]:
        print(
            f"{r['code']}    {r['probability']:23.3%}   {r['span_angstrom']:11.2f}   {r['axial_angstrom']:10.2f}   {r['clock']:12d}"
        )
    if args.out:
        print(len(answers), "choices written to", args.out)
