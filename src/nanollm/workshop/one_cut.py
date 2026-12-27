"""Can one specific tooth change, with no mounting adjustment, reproduce the learned policies?"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, repair, repair_results, results

from . import assess, cache, compare, reset_test, traces

CONFIG = Path("configs/one-cut.json")
PIN = "1debe289adc8f42b0716ed1ef0e6d679dd863eb8d9d51bf8c3cc6d98d5b1f041"
ROOT = Path("runs/one-cut")
SEAL = Path("reports/one-cut-selection.json")
EVIDENCE = Path("reports/one-cut-trials.json.gz")
CONTROL = Path("reports/repairs-selection.json")


def inputs():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed one-cut control")
    cfg = json.loads(CONFIG.read_bytes())["inputs"]
    base = repair_results.locked(CONTROL, cfg["repairs-selection"])
    trained = assess.locked(assess.SEAL, cfg["repair-training-selection"])
    if len(base["builds"]) != 2 * len(trained["builds"]):
        raise ValueError("Unbalanced session counts")
    return cfg, base, trained


def offer(b):
    return replace(b, driver=0, follower=59)


def retain(b, before, after):
    if not 0 <= before <= 1 or not 0 <= after <= 1 or b == offer(b) and before != after:
        raise ValueError("Invalid scores for the two machines")
    return offer(b) if after > before else b


def add(bank, build, rows, role):
    if bank.setdefault(build, (rows, role))[0] != rows:
        raise ValueError("Different measurements on the same installation")


def known_training(original, learned, base, trained):
    """Collect only 20 fs measurements, including all superseded attempts."""
    trials = repair_results.read(original)
    reproduced, batches = assess.select(learned, trained["models"])
    if repair_results.candidates(trials) != base or reproduced != trained:
        raise ValueError("Changed coarse deployments")
    proof = {}
    for group, batch in zip(batches, assess.batches(), strict=True):
        parent = learned / "choices" / f"batch-{batch[0]:03}"
        for item in ("initial", "edits-0", "edits-1"):
            for (build, s), row in traces.measurements(parent / (item + ".json.gz")).items():
                add(proof, (build, s), row, "gpt")
        for i in batch:
            if group["stamp"] != trials[i]["origin"]:
                raise ValueError("Inconsistent training simulator")
    for i, trial in enumerate(trials):
        b, s, _ = repair.assignment(i)
        folder = original / "fit" / f"session-{i:03}"
        found = {}
        add(found, b, league.restore(folder / "initial.json.gz")["results"], "opening")
        for name, arm in trial["arms"].items():
            for j, t in enumerate(arm["turns"]):
                if t["changed"]:
                    row = league.restore(folder / f"{name}-{j}.trial.json.gz")["results"]
                    add(found, game.Build(*t["build"]), row, "controls")
        for design in dict.fromkeys([b, offer(b)]):
            if (design, s) in proof:
                add(found, design, *proof[design, s])
        yield i, trial["origin"], found


def pair(root, i, label, stamp, bank, lock, pool, reserve):
    """Reuse any exact match, integrate only a previously unmeasured assembly."""
    repair.consistent(stamp, live=pool is not None)
    b, seen, other = repair.assignment(i)
    trial = label != "select"
    if trial != bool(lock) or trial and label not in repair.plan()["test"]["panels"]:
        raise ValueError("Require a lock on both fine panels only")
    mode = repair.plan()["test" if trial else "select"]
    s = other if label == "transfer" else seen
    c = offer(b)
    if b not in bank:
        raise ValueError("Missing unmodified reference")
    key = f"{label}-{i:03}"
    path = root / (key + ".json.gz")
    if c not in bank:
        if pool is not None:
            cache.budget(root, reserve, 1_000_000)
        origin = dict(
            protocol=PIN, source=digest(Path(__file__)), selection=lock, stamp=stamp, id=key
        )
        row = repair.measurement(pool, path, c, s, mode, stamp=origin)
        add(bank, c, row, "new")
    elif path.exists():
        raise ValueError("Unexpected new measurements on an existing machine")
    for build in (b, c):
        game.check(build, s, mode, bank[build][0])
    return bank[c][1], bank[b][0], bank[c][0]


def proposal(i, source, x, y):
    b = repair.assignment(i)[0]
    a, c = game.grade(x), game.grade(y)
    return dict(
        index=i,
        opening=b.program,
        fixed=offer(b).program,
        conditional=retain(b, a, c).program,
        grades=[a, c],
        source=source,
        evidence=fingerprint([x, y]),
    )


def select(root, controls, learned, pool=None, reserve=10):
    cfg, base, trained = inputs()
    choices = []
    for i, stamp, known in known_training(controls, learned, base, trained):
        source, a, b = pair(root, i, "select", stamp, known, None, pool, reserve)
        choices.append(proposal(i, source, a, b))
        if pool is not None and (i + 1) % 8 == 0:
            print("Compared through", i + 1, flush=True)
    return dict(protocol=PIN, inputs=cfg, source=digest(Path(__file__)), builds=choices)


def locked(path, sha):
    if not sha or digest(path) != sha:
        raise ValueError("Expected the published one-cut selection hash")
    cfg = inputs()[0]
    book = json.loads(path.read_bytes())
    if (
        book["protocol"] != PIN
        or book["inputs"] != cfg
        or book["source"] != digest(Path(__file__))
        or len(book["builds"]) != repair.size()
    ):
        raise ValueError("Changed one-cut design")
    for i, r in enumerate(book["builds"]):
        b = repair.assignment(i)[0]
        if (
            r["index"] != i
            or r["opening"] != b.program
            or r["fixed"] != offer(b).program
            or r["conditional"] != retain(b, *r["grades"]).program
            or r["source"] not in ("opening", "controls", "gpt", "new")
        ):
            raise ValueError("Changed coarse choice")
    return book


def known_tests(i, label, controls, learned, sets):
    cfg, base, trained = sets
    designs = base["builds"][i]
    old = repair_results.panel(controls, cfg["repairs-selection"], i, label, designs)
    known = {}
    for k, build in designs.items():
        add(
            known,
            game.Build(*build),
            old["results"][k],
            "opening" if k == "opening" else "controls",
        )
    if i < len(trained["builds"]):
        builds = trained["builds"][i]
        ref = assess.panel(learned, cfg["repair-training-selection"], i, label, builds)
        if old["origin"] != ref["origin"]:
            raise ValueError("Different simulators")
        for k, v in builds.items():
            add(known, game.Build(*v), ref["results"][k], "gpt")
    return old["origin"], known


def play(root, controls, learned, sha, pool=None, reserve=10):
    data = inputs()
    saved = {}
    for i in range(repair.size()):
        for label in repair.plan()["test"]["panels"]:
            stamp, known = known_tests(i, label, controls, learned, data)
            saved[i, label] = pair(root, i, label, stamp, known, sha, pool, reserve)
        if pool is not None and (i + 1) % 8 == 0:
            print("Checked through", i + 1, flush=True)
    return saved


def files(book, rows):
    for i, entry in enumerate(book["builds"]):
        if entry["source"] == "new":
            yield f"select-{i:03}.json.gz"
        for label in repair.plan()["test"]["panels"]:
            if rows[i, label][0] == "new":
                yield f"{label}-{i:03}.json.gz"


def evidence(root, book, rows, sha):
    keys = list(files(book, rows))
    if set(keys) != {p.name for p in root.glob("*.json.gz")}:
        raise ValueError("Incomplete one-cut record")
    return dict(protocol=PIN, selection=sha, extra={k: league.restore(root / k) for k in keys})


def restore(root, bundle, sha):
    if (
        root.exists()
        or root.is_symlink()
        or bundle["protocol"] != PIN
        or bundle["selection"] != sha
    ):
        raise ValueError("Use a fresh folder and matching record")
    names = {
        f"{k}-{i:03}.json.gz" for k in ("select", "same", "transfer") for i in range(repair.size())
    }
    if not bundle["extra"].keys() <= names:
        raise ValueError("Unexpected measurement address")
    root.mkdir(parents=True)
    for name in sorted(names & bundle["extra"].keys()):
        league.store(root / name, bundle["extra"][name])


def study(book, rows, sha, learned, *, reset=None, reset_sha=None):
    cfg, _, trained = inputs()
    later = reset is not None
    if later:
        ids = reset_test.sessions()
        mappings = reset_test.locked(reset_test.SEAL, reset_sha)["builds"]
    else:
        ids = range(assess.cfg()["sessions"])
        mappings = trained["builds"]
    roles = ("sft", "league", "reset") if later else ("sft", "league")
    draws = compare.resample()
    info = {}
    for label in repair.plan()["test"]["panels"]:
        table = {k: [] for k in ("opening", "fixed", "conditional", *roles)}
        for i, mapping in zip(ids, mappings, strict=True):
            commit = book["builds"][i]
            _, a, b = rows[i, label]
            group = {}
            for name, z in (("opening", a), ("fixed", b)):
                add(group, game.Build(*commit[name]), z, name)
            table["opening"].append([a])
            table["fixed"].append([b])
            table["conditional"].append([group[game.Build(*commit["conditional"])][0]])
            if later:
                extra = assess.panel(reset, reset_sha, i, label, reset_test.slots(mapping))[
                    "results"
                ]
                extra = reset_test.named({k: extra[k] for k in reset_test.SLOTS}) | {
                    "opening": extra["opening"]
                }
            else:
                extra = assess.panel(learned, cfg["repair-training-selection"], i, label, mapping)[
                    "results"
                ]
            for k, measurements in extra.items():
                add(group, game.Build(*mapping[k]), measurements, k)
            for name in roles:
                table[name].append([extra[name]])
        z = {k: results.scores(groups) for k, groups in table.items()}
        pairs = [(k, c) for k in roles for c in ("conditional", "fixed")] + [
            ("conditional", "fixed"),
            ("conditional", "opening"),
            ("fixed", "opening"),
        ]
        info[label] = dict(
            summaries={k: results.summarize(v) for k, v in z.items()},
            contrasts={a + "-" + b: compare.compare(z[a], z[b], draws) for a, b in pairs},
            sources=dict(Counter(rows[i, label][0] for i in ids)),
        )
    choice = [book["builds"][i] for i in ids]
    return dict(
        protocol=PIN,
        selection=sha,
        reset=reset_sha,
        first=ids.start,
        stop=ids.stop,
        conditional_edits=sum(v["opening"] != v["conditional"] for v in choice),
        sources=dict(Counter(v["source"] for v in choice)),
        agree={
            k: sum(v["conditional"] == d[k] for v, d in zip(choice, mappings, strict=True))
            for k in roles
        },
        panels=info,
        primary=info["transfer"]["contrasts"]["league-conditional"]["grade"],
    )
