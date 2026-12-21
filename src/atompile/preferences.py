"""Conversational preference pairs from leagues with recorded design duels."""

from __future__ import annotations

import math
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears.tournament import fingerprint

from . import release, sft
from .fetch import atomic_json, digest
from .resources import CARDS

SETS = ("assembly", *sft.PROGRAMS)
TEXT = pa.string()
SCHEMA = pa.schema(
    dict(
        id=TEXT,
        request_id=TEXT,
        pair_id=TEXT,
        group=TEXT,
        epoch=pa.int16(),
        duel=pa.int16(),
        prompt=sft.CHAT,
        chosen=sft.CHAT,
        rejected=sft.CHAT,
        chosen_utility=pa.float64(),
        rejected_utility=pa.float64(),
        challenges=pa.int16(),
        chosen_passes=pa.int16(),
        rejected_passes=pa.int16(),
        policy_won=pa.bool_(),
        payoff=pa.float64(),
    )
)
FIELDS = ("pair", "window_id")
ERRORS = (
    "spacing_error_angstrom",
    "axial_error_angstrom",
    "driver_start",
    "sigma_multiplier",
    "cold_start",
    "pitch_ps",
    "load_pn_nm",
    "support_nn",
    "goal",
    "dt_ps",
    "requested_pitches",
)


def inputs(parent, name):
    key = f"data/{name}/play/{name}-play.parquet"
    path = parent.path(key)
    f = pq.ParquetFile(path)
    meta = parent.files[key]
    if (
        meta["config"] != name
        or meta["split"] != "play"
        or not meta["rows"]
        or meta["rows"] != f.metadata.num_rows
        or parent.counts[name]["play"] != meta["rows"]
    ):
        raise ValueError("Unexpected source split or count")
    for batch in f.iter_batches(2048):
        for r in batch.to_pylist():
            if r["split"] != "play":
                raise ValueError("Non-play row")
            yield r


def check_program(row, codes):
    if len(codes) != 5 or any(
        len(c) != 3 or c[0] != str(i) or not c.isascii() or not c.isdigit() or c not in allowed
        for i, (c, allowed) in enumerate(zip(codes, row["legal_codes"], strict=True))
    ):
        raise ValueError("Illegal program")


def prompt_table(rows, legend, library, *, powered=False):
    prompts = {}
    for row in rows:
        key = row["request_id"]
        if (
            key in prompts
            or not row["prompt"].strip()
            or "<|" in row["prompt"]
            or row["target"] is not None
            or row["target_utility"] is not None
            or row.get("target_index") is not None
            or row["pair"] not in ("S8-S8", "S8-S16", "S16-S16")
        ):
            raise ValueError("Unexpected target, request or family")
        text = (
            sft.program_prompt(row, legend, powered=powered)
            if library
            else sft.assembly_prompt(row["prompt"], row["pair"], row["legal_codes"], legend)
        )
        prompts[key] = dict(row, text=text)
    if not prompts:
        raise ValueError("Missing league requests")
    return prompts


def join(prompts, row):
    q = prompts[row["request_id"]]
    if any(q[k] != row[k] for k in FIELDS):
        raise ValueError("Different operating window")
    return q


@dataclass(frozen=True)
class Attempt:
    codes: tuple[str, ...]
    utility: float
    passes: int
    return_: float | None


def measurements(prompts, rows, library):
    """Each score uses one nominal trial and two shared errors in challenge order."""
    staged = defaultdict(dict)
    stresses = {}
    expected = set()
    for key in prompts:
        for epoch in [None] if library else range(1, 5):
            for k in range(16 if library else 8):
                expected.add((key, epoch, k))
    for r in rows:
        q = join(prompts, r)
        i, e, j, c = r["request_id"], r["epoch"], r["candidate"], r["challenge"]
        game = (i, e, j)
        if (
            game not in expected
            or c not in (0, 1, 2)
            or c in staged[game]
            or r["requested_pitches"] != (3 if library else 2)
            or not -1.000001 <= r["utility"] <= 1.000001
        ):
            raise ValueError("Invalid candidate, challenge or utility")
        conditions = tuple(r[k] for k in ERRORS)
        if (
            q["goal"] != r["goal"]
            or q["support_nn"] != r["support_nn"]
            or stresses.setdefault((i, e, c), conditions) != conditions
        ):
            raise ValueError("Unpaired disturbances")
        check_program(q, r["codes"])
        if library:
            if (
                r["method"] != "library"
                or r["opponent"] is not None
                or r["match_return"] is not None
                or r["codes"] != q["programs"][j]
            ):
                raise ValueError("Changed library measurement")
        elif (
            r["method"] != ("policy" if j < 4 else "opponent")
            or r["opponent"] != (j + 4) % 8
            or r["match_return"] is None
        ):
            raise ValueError("Changed assembly match")
        staged[game][c] = (
            tuple(r["codes"]),
            r["episode_utility"],
            r["match_return"],
            r["utility"],
            int(r["admissible"]),
        )
    if set(staged) != expected:
        raise ValueError("Missing candidate")
    outcomes = {}
    for k, trial in staged.items():
        if set(trial) != {0, 1, 2} or len({row[:3] for row in trial.values()}) != 1:
            raise ValueError("Missing or inconsistent challenge")
        codes, u, r = trial[0][:3]
        values = [trial[j][3] for j in range(3)]
        measured = 0.25 * values[0] + 0.25 * sum(values) / 3 + 0.5 * min(values)
        if not math.isclose(u, measured, abs_tol=1e-12, rel_tol=0):
            raise ValueError("Wrong robust utility")
        outcomes[k] = Attempt(codes, u, sum(a[4] for a in trial.values()), r)
    return outcomes


def powered_attempts(prompts, motion, scores):
    """Regrade two matched challenges. Keep every score including unseated failures."""
    from nanollm.library.motor_score import grade
    from nanollm.synthesis.space import robustness

    expected = {(i, j) for i in prompts for j in range(16)}
    staged = defaultdict(dict)
    stresses = {}
    keys = (
        "spacing_error_angstrom",
        "axial_error_angstrom",
        "driver_start",
        "sigma_multiplier",
        "condition",
        "pitch_ps",
        "load_pn_nm",
        "support_nn",
        "dt_ps",
        "pitches",
        "stiffness_n_m",
        "damping_ratio",
        "requested_steps",
    )
    for r in motion:
        q = join(prompts, r)
        i, j, c = r["request_id"], r["candidate"], r["challenge"]
        signature = tuple(r[k] for k in keys)
        if (
            (i, j) not in expected
            or c not in (0, 3)
            or c in staged[i, j]
            or r["condition"] != ("warm" if c == 0 else "rest")
            or r["refined"]
            or r["pitches"] != 4
            or r["load_pn_nm"] != q["load_pn_nm"] * (1 if c == 0 else -1)
            or r["pitch_ps"] != q["pitch_ps"]
            or r["support_nn"] != q["support_nn"]
            or r["stiffness_n_m"] != 100
            or r["damping_ratio"] != 0.3
            or stresses.setdefault((i, c), signature) != signature
            or r["codes"] != q["programs"][j]
        ):
            raise ValueError("Unpaired steady-motor trials")
        observation = grade(r, SimpleNamespace(goal=q["goal"], support=q["support_nn"]))
        if (
            observation["admissible"] != r["admissible"]
            or observation["credit"] != r["credit"]
            or not -1 <= observation["utility"] <= 1
        ):
            raise ValueError("Different motor work or acceptance")
        staged[i, j][c] = observation
    result = {}
    for s in scores:
        q = join(prompts, s)
        i, j = s["request_id"], s["candidate"]
        if (
            (i, j) not in expected
            or not s["in_library"]
            or s["chosen_by"] is not None
            or set(staged[i, j]) != {0, 3}
            or s["codes"] != q["programs"][j]
        ):
            raise ValueError("Missing powered outcome or unexpected choice")
        observations = [staged[i, j][c] for c in (0, 3)]
        if s["utility"] != robustness(observations):
            raise ValueError("Different powered reward")
        expected.remove((i, j))
        result[i, None, j] = Attempt(
            tuple(s["codes"]), s["utility"], sum(r["admissible"] for r in observations), None
        )
    if expected:
        raise ValueError("Incomplete motor game")
    return result


def payoff(a, b):
    gap = a.utility - b.utility
    return float(0.5 * np.sign(gap) + 0.5 * np.tanh(3 * gap))


def duels(prompts, attempts, games=None):
    if games is None:
        for key, q in prompts.items():
            for e in range(1, 5):
                for j in range(4):
                    a, b = attempts[key, e, j], attempts[key, e, j + 4]
                    if a.return_ != -b.return_ or not math.isclose(
                        a.return_, payoff(a, b), abs_tol=1e-13, rel_tol=0
                    ):
                        raise ValueError("Changed symmetric payoff")
                    yield q, e, j, a, b, a.return_
    else:
        seen = set()
        for row in games:
            q = join(prompts, row)
            key, e, j = row["request_id"], row["epoch"], row["duel"]
            if (
                not 0 <= e < 8
                or not 0 <= j < 16
                or not -1 <= row["rival_epoch"] <= e
                or (key, e, j) in seen
                or any(not 0 <= row[col] < 16 for col in ("proposal", "rival"))
            ):
                raise ValueError("Invalid whole-program contest")
            seen.add((key, e, j))
            a, b = (attempts[key, None, row[n]] for n in ("proposal", "rival"))
            if (
                a.utility != row["utility"]
                or b.utility != row["rival_utility"]
                or float(np.float32(payoff(a, b))) != row["payoff"]
            ):
                raise ValueError("Mismatched whole-program payoff")
            yield q, e, j, a, b, row["payoff"]
        if len(seen) != 128 * len(prompts):
            raise ValueError("Missing library contest")


def example(family, q, epoch, duel, a, b, score):
    if score == 0:
        return None
    if score < 0:
        a, b = b, a
    if a.utility <= b.utility or a.codes == b.codes:
        raise ValueError("Inconsistent preference")
    req = q["request_id"]
    return dict(
        id=fingerprint([family, req, epoch, duel]),
        request_id=req,
        pair_id=fingerprint([family, req, *sorted((a.codes, b.codes))]),
        group="assembly/" + q["pair"],
        epoch=epoch,
        duel=duel,
        prompt=[dict(role="user", content=q["text"])],
        chosen=[dict(role="assistant", content=" ".join(a.codes))],
        rejected=[dict(role="assistant", content=" ".join(b.codes))],
        chosen_utility=a.utility,
        rejected_utility=b.utility,
        challenges=2 if family == "powered" else 3,
        chosen_passes=a.passes,
        rejected_passes=b.passes,
        policy_won=bool(score > 0),
        payoff=abs(score),
    )


def export(pkg, parent, family, legend, scratch):
    def table(name):
        return inputs(parent, family + "_" + name)

    library = family in sft.PROGRAMS
    is_powered = family == "powered"
    prompts = prompt_table(table("prompts"), legend, library, powered=is_powered)
    observed = (
        powered_attempts(prompts, table("motion"), table("scores"))
        if is_powered
        else measurements(prompts, table("motion"), library)
    )
    records = table("games") if library else None
    stats = Counter(duels=0, ties=0, rows=0, policy_wins=0, chosen_all_pass=0, neither_all_pass=0)
    pairs = {}
    batch = []
    seq = 0

    def flush():
        nonlocal seq
        path = scratch / f"{family}-{seq:04d}.parquet"
        tab = pa.Table.from_pylist(batch, schema=SCHEMA)
        pq.write_table(tab, path, compression="zstd", compression_level=6, row_group_size=1024)
        if not pq.ParquetFile(path).read(use_threads=False).equals(tab):
            raise ValueError("Preference encoding mismatch")
        pkg.table(family, "train", path, rows=len(batch))
        seq += 1
        path.unlink()
        batch.clear()

    for match in duels(prompts, observed, records):
        stats["duels"] += 1
        out = example(family, *match)
        if out is None:
            stats["ties"] += 1
            continue
        pairs.setdefault(out["pair_id"], set()).add(out["chosen"][0]["content"])
        stats["rows"] += 1
        stats["policy_wins"] += int(out["policy_won"])
        stats["chosen_all_pass"] += int(out["chosen_passes"] == out["challenges"])
        stats["neither_all_pass"] += int(
            max(out["chosen_passes"], out["rejected_passes"]) < out["challenges"]
        )
        batch.append(out)
        if len(batch) == 4096:
            flush()
    if batch:
        flush()
    if not seq:
        raise ValueError("No strict preferences")
    return dict(
        **stats,
        requests=len(prompts),
        unique_pairs=len(pairs),
        contradictions=sum(len(v) > 1 for v in pairs.values()),
    )


def build(source, dest, *, sha256=None, card=CARDS / "preferences.md", families=SETS):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Keep the preference edition outside its parent")
    if not families or len(set(families)) != len(families) or set(families) - set(SETS):
        raise ValueError("Choose distinct league sources")
    parent = sft.Parent(source, sha256)
    rotor = pq.ParquetFile(parent.path(sft.PARTS)).read(columns=["part", "edit", "operations"])
    legend = sft.cuts_for(rotor.to_pylist())
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < 1_000_000_000:
        raise ValueError("Insufficient space for temporary preference tables")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".preferences-") as tmp:
        scratch = Path(tmp)
        pkg = release.Package(scratch / "preferences", link_large=False)
        stats = {f: export(pkg, parent, f, legend, scratch) for f in SETS if f in families}
        notice = sft.PREFIX + "Diamond_Machine_Parts.LICENSE"
        pkg.add(parent.path(notice), notice, sha256=parent.used[notice])
        meta = dict(
            version="atompile-preferences-v1",
            parent=parent.sha256,
            inputs=parent.used,
            leagues=stats,
        )
        atomic_json(scratch / "edition.json", meta)
        pkg.add(scratch / "edition.json", "provenance/edition.json")
        manifest = pkg.finish(
            card, "AtomPile Preferences", next(iter(stats)), {"PARENT": parent.sha256}
        )
        report = dict(
            sha256=digest(pkg.path / "manifest.json"),
            parent=parent.sha256,
            leagues=stats,
            counts=manifest["counts"],
            bytes=sum(v["bytes"] for v in manifest["files"].values())
            + sum((pkg.path / name).stat().st_size for name in ("README.md", "manifest.json")),
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        pkg.path.rename(dest)
    return report
