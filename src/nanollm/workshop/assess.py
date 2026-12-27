"""Compare two feedback-guided repairs, then seal all decisions before transfer."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, program, repair

from . import cache, contest, generate, head, study, supervised

BATCH = 8
SEAL = Path("reports/repair-training-selection.json")
ROOT = study.ROOT / "evaluation"


def cfg():
    return study.settings()["evaluation"]


def names():
    return tuple(cfg()["policies"])


def preparation(root, *, load):
    """Replay the full trajectory chain. Exclude rehearsal and intermediate factors."""
    sft = root / "supervised"
    online = root / "league"
    with league.lock(sft, verify=True), league.lock(online, verify=True):
        chosen = supervised.chosen(sft)
        summary = contest.train(online, chosen)
        last = online / f"round-{len(summary['rounds']) - 1:03}" / "adapter.safetensors"
        if digest(last) != summary["adapter"] or names() != ("base", "sft", "league"):
            raise ValueError("Unexpected policies")
        origin = dict(
            supervised=digest(sft / "supervised.json"),
            updates=digest(online / "league.json"),
            base=study.settings()["revision"],
            sft=digest(chosen),
            league=digest(last),
        )
        factors = None
        if load:
            factors = dict(base=None, sft=load_file(chosen), league=load_file(last))
        return origin, factors


def batches(start=0, stop=None):
    n = cfg()["sessions"]
    end = n if stop is None else stop
    if not (0 <= start < end <= n and start % BATCH == 0 and (end % BATCH == 0 or end == n)):
        raise ValueError("Split only between complete decoder batches")
    if n > repair.size() or n % len(game.openings()):
        raise ValueError("Expected a balanced prefix of repair sessions")
    for offset in range(start, end, BATCH):
        yield list(range(offset, min(end, offset + BATCH)))


def inputs(indices, origin):
    return dict(
        indices=indices,
        origin=origin,
        plan=study.PIN,
        batch=BATCH,
        script=digest(Path(__file__)),
        decoder=digest(Path(generate.__file__)),
        head=digest(Path(head.__file__)),
    )


def group(path, key, builds, stresses, mode, pool):
    """Test each distinct (geometry, installation) exactly once within this call."""
    labels = list(zip(builds, stresses, strict=True))
    pairs = list(dict.fromkeys(labels))
    where = dict(key=key, mode=mode, pairs=[[b.program, s.vector] for b, s in pairs])
    if not path.is_file():
        if pool is None:
            raise ValueError("Missing simulator result")
        values = []
        if pairs:
            b, s = zip(*pairs, strict=True)
            values = game.matches(pool, b, s, mode)
        league.store(path, dict(where=where, records=values))
    data = league.restore(path)
    if data["where"] != where:
        raise ValueError("Different builds or measurements")
    tested = {
        (b, s): game.check(b, s, mode, z) for (b, s), z in zip(pairs, data["records"], strict=True)
    }
    count = dict(launches=4 * len(pairs), steps=sum(m["steps"] for r in tested.values() for m in r))
    return [tested[k] for k in labels], count


def verify_greedy(row, prompts, policies):
    if row["conditioning"] != fingerprint(dict(prompts=prompts, policies=policies)):
        raise ValueError("Changed policy or observations")
    table = torch.tensor(row["probabilities"], dtype=torch.float32)
    if (
        table.shape != (len(prompts), head.N_FIELDS, head.WORDS)
        or not torch.isfinite(table).all()
        or (table < 0).any()
        or table[:, ~head.field_mask("cpu")].any()
        or not torch.allclose(table.sum(-1), torch.ones_like(table[:, :, 0]), rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("Unexpected conditional probabilities")
    edits = [program.Edit.parse(v) for v in row["codes"]]
    if [list(m.values) for m in edits] != table.argmax(-1).tolist():
        raise ValueError("Wrong greedy edit")
    if len(row["tokens"]) != len(prompts) or any(
        type(n) is not int or not 0 < n <= study.settings()["examples"]["length_limit"] - 5
        for n in row["tokens"]
    ):
        raise ValueError("Incorrect input lengths")
    return edits


def decoder(net, codec, check, factors):
    def launch(prompts, policies):
        tape = generate.generate(net, codec, check, prompts, policies, factors, log=True)
        return dict(
            conditioning=fingerprint(dict(prompts=prompts, policies=policies)),
            codes=tape.codes,
            probabilities=tape.probabilities.tolist(),
            tokens=tape.lengths.tolist(),
        )

    return launch


def repairs(root, indices, origin, pool=None, respond=None, *, recompute=False):
    """Never select, filter or promote between the two decisions."""
    folder = root / "choices" / f"batch-{indices[0]:03}"
    frame = folder / "session.json.gz"
    args = inputs(indices, origin)
    if not frame.is_file():
        if pool is None:
            raise ValueError("Missing session header")
        league.store(frame, dict(parameters=args, simulator=repair.identity()))
    source = league.restore(frame)
    if source["parameters"] != args:
        raise ValueError("Different training run or batch")
    repair.consistent(source["simulator"], live=pool is not None)
    key = digest(frame)
    mode = repair.plan()["select"]
    initial, stress, _ = zip(*(repair.assignment(i) for i in indices), strict=True)
    opening, counts = group(folder / "initial.json.gz", key, initial, stress, mode, pool)
    # Exactly one initial measurement is shared among all three models.
    pairs = [(j, k) for j in range(len(indices)) for k in names()]
    policies = [k for j, k in pairs]
    records = [
        dict(index=i, opening=b.program, stress=s.vector, arms={})
        for i, b, s in zip(indices, initial, stress, strict=True)
    ]
    lines = [[(initial[j], opening[j])] for j, k in pairs]
    attempts = [[] for _ in pairs]
    costs = [counts]
    hashes = [digest(folder / "initial.json.gz")]
    for step in range(repair.N_STEPS):
        prompts = [
            program.describe(line[-1][0], stress[j], line[-1][1])
            for line, (j, k) in zip(lines, pairs, strict=True)
        ]
        path = folder / f"answers-{step}.json.gz"
        if not path.is_file() or recompute:
            if respond is None or pool is None and not path.is_file():
                raise ValueError("Missing generated answers")
            league.store(path, respond(prompts, policies))
        raw = league.restore(path)
        moves = verify_greedy(raw, prompts, policies)
        builds = [move.apply(line[-1][0]) for move, line in zip(moves, lines, strict=True)]
        changed = [i for i, b in enumerate(builds) if b != lines[i][-1][0]]
        tests = folder / f"edits-{step}.json.gz"
        rows, cost = group(
            tests,
            key,
            [builds[i] for i in changed],
            [stress[pairs[i][0]] for i in changed],
            mode,
            pool,
        )
        measured = dict(zip(changed, rows, strict=True))
        costs.append(cost)
        hashes.extend((digest(path), digest(tests)))
        for i, (b, move) in enumerate(zip(builds, moves, strict=True)):
            prior, parent = lines[i][-1]
            trials = measured.get(i, parent)
            attempts[i].append(
                dict(
                    code=str(move),
                    diagnosis=program.diagnosis(parent),
                    build=b.program,
                    changed=prior != b,
                    prompt_tokens=raw["tokens"][i],
                    passed=game.report(trials)["passed"],
                )
            )
            lines[i].append((b, trials))
    for (j, k), line, turns in zip(pairs, lines, attempts, strict=True):
        selected = repair.choice(line)
        records[j]["arms"][k] = dict(**selected, turns=turns, records=line[selected["choice"]][1])
    return dict(stamp=source["simulator"], records=records, costs=costs, files=[key, *hashes])


def select(root, origin):
    groups = [repairs(root, idx, origin) for idx in batches()]
    table = []
    for j, record in enumerate(v for group in groups for v in group["records"]):
        start, seen, _ = repair.assignment(j)
        if (
            j != record["index"]
            or start.program != record["opening"]
            or seen.vector != record["stress"]
            or tuple(record["arms"]) != names()
        ):
            raise ValueError("Unexpected openings, measurements or policies")
        table.append(
            dict(opening=start.program, **{k: record["arms"][k]["build"] for k in names()})
        )
    decision = dict(
        protocol=study.PIN,
        models=origin,
        files=fingerprint([g["files"] for g in groups]),
        source=digest(Path(__file__)),
        builds=table,
    )
    return decision, groups


def locked(path, sha):
    if not path.is_file() or not sha or digest(path) != sha:
        raise ValueError("Use the published repair training selection hash")
    table = json.loads(path.read_bytes())
    if (
        table["protocol"] != study.PIN
        or table["source"] != digest(Path(__file__))
        or table["models"]["base"] != study.settings()["revision"]
        or len(table["builds"]) != cfg()["sessions"]
    ):
        raise ValueError("Unexpected deployment")
    for i, row in enumerate(table["builds"]):
        if set(row) != {"opening", *names()} or row["opening"] != repair.assignment(i)[0].program:
            raise ValueError("Changed policies or opening")
        for item in row.values():
            if game.Build(*item).program != item:
                raise ValueError("Invalid design")
    return table


def panel(root, sha, index, label, fixed, pool=None):
    """Assess only locked decisions. Include the start as a cross-study replication check."""
    mode = repair.plan()["test"]
    if label not in mode["panels"]:
        raise ValueError("Unexpected transfer panel")
    path = root / label / f"session-{index:03}"
    origin = path / "origin.json.gz"
    if not origin.exists():
        if pool is None:
            raise ValueError("Missing evaluation")
        league.store(origin, repair.identity())
    stamp = league.restore(origin)
    repair.consistent(stamp, live=pool is not None)
    _, seen, hidden = repair.assignment(index)
    installation = seen if label == "same" else hidden
    tags = ("opening", *names())
    builds = [game.Build(*fixed[n]) for n in tags]
    key = fingerprint(dict(stamp=digest(origin), order=tags, sha=sha, index=index, panel=label))
    records, cost = group(
        path / "trials.json.gz", key, builds, [installation] * len(tags), mode, pool
    )
    return dict(
        origin=stamp,
        results=dict(zip(tags, records, strict=True)),
        counts=cost,
        file=digest(path / "trials.json.gz"),
    )


def run_panel(root, path, sha, indices, pool=None, reserve=10):
    book = locked(path, sha)
    for i in indices:
        if pool is not None:
            cache.budget(root, reserve, 1_000_000)
        for label in repair.plan()["test"]["panels"]:
            panel(root, sha, i, label, book["builds"][i], pool)
        print("Checked both panels for", i + 1, "of", cfg()["sessions"], flush=True)
