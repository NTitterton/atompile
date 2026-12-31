"""Run the public AtomBench players at all six positions. Grading has its own entry point."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

from atompile import six_orders as api
from atompile.fetch import digest
from nanollm.rival import league

from . import practice_model as p

a = api.first
CHUNK = 4_000_000


def part(rows, index):
    if type(index) is not int or index not in range(len(api.GROUPS)):
        raise ValueError("Wrong group")
    return rows[2 * index * api.N : 2 * (index + 1) * api.N]


def tokens(rows, codec, sha, index):
    orders = list(api.GROUPS[index])
    packet = part(rows, index)
    batch = p.token.tokenize([r["prompt"] for r in packet], codec)
    stats = batch.description
    if stats["longest"] != 380 or stats["tokens"] != 241980 or stats["rows"] != 768:
        raise ValueError("Unexpected next-token inputs")
    return batch, dict(
        mode="six-orders",
        packet=a.s.RECEIPT,
        revision=codec.revision,
        tokenizer=sha,
        orders=orders,
        tokens=stats,
        microbatch=1,
        final_batch=1,
        alphabet=a.s.LETTERS,
    )


def experiment(args):
    cfg = api.config()
    for key, pin in cfg["sources"].items():
        path = Path(key)
        if path.suffix == ".py" and digest(path) != pin:
            raise ValueError("Different study code")
    prev = a.REPORT
    if digest(prev) != cfg["sources"][str(prev)]:
        raise ValueError("Use the pinned adapter receipt")
    proof = a.s.parse(prev.read_bytes())
    files, models = p.weights(args.root, cfg["models"]["rebuild"])
    if any(proof[k] != v for k, v in models.items()) or proof["source"] != p.source():
        raise ValueError("Different original models or inference code")
    rows = api.questions()
    codec, sha = p.token.common.encoder(args.checkpoints)
    if sha != proof["inputs"]["tokenizer"] or codec.revision != proof["inputs"]["revision"]:
        raise ValueError("Different checkpoint")
    meta = dict(
        rule=api.PIN,
        prompts=a.sha(a.encode(rows)),
        source=digest(Path(api.__file__)),
        worker=digest(Path(__file__)),
        players=list(a.POLICIES),
        **models,
    )
    return rows, files, codec, sha, meta


def plan(args):
    rows, _, codec, sha, meta = experiment(args)
    plans = [tokens(rows, codec, sha, j)[1] for j in range(len(api.GROUPS))]
    league.ensure(api.PLAN, dict(**meta, plans=plans), verify=args.action == "validate")
    api.guide(api.config())
    print("Inputs", digest(api.PLAN), [r["tokens"]["tokens"] for r in plans])


def directory(args, k):
    root = args.output
    if root is None or root.is_symlink() or root.resolve() != root.absolute():
        raise ValueError("Choose a real path for the predictions")
    folder = root / ("first" if k == 0 else "repeat")
    if folder.is_symlink() or k not in (0, 1):
        raise ValueError("Unsafe or unknown traversal")
    return folder


def file(folder, j):
    return folder / f"group-{j}.json"


def stored(where):
    if not where.is_file() or where.is_symlink() or where.stat().st_size > CHUNK:
        raise ValueError("Expected a small prediction group")
    return a.s.parse(where.read_bytes())


def predict(args, plan):
    j = args.group
    k = int(args.reverse)
    folder = directory(args, k)
    expected = set(range(j + 1, len(api.GROUPS)) if k else range(j))
    first = directory(args, 0)
    if k:
        if set(first.iterdir()) != {file(first, t) for t in range(len(api.GROUPS))}:
            raise ValueError("Complete the first traversal")
    elif directory(args, 1).exists():
        raise ValueError("Already on the second traversal")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if set(folder.iterdir()) != {file(folder, t) for t in expected}:
        raise ValueError("Changed group order or existing files")
    p.cache.budget(folder, args.reserve_gb, 2 * CHUNK)
    rows, files, codec, sha, meta = experiment(args)
    batch, note = tokens(rows, codec, sha, j)
    if any(plan[key] != v for key, v in meta.items()) or note != plan["plans"][j]:
        raise ValueError("Changed tokenizer, inputs or weights")
    start = time.monotonic()
    scores, prefix = p.predict(args.checkpoints, codec, batch, note, files, args.guard_service)
    elapsed = time.monotonic() - start
    run = dict(
        group=j,
        traversal=k,
        inputs=a.sha(a.encode(note)),
        scores=a.sha(a.encode(scores)),
        prefix=prefix,
        seconds=elapsed,
    )
    if k:
        old = stored(file(first, j))
        if prefix != old["run"]["prefix"] or a.encode(scores) != a.encode(old["scores"]):
            raise ValueError("The raw scores or prefix did not repeat")
    result = dict(run=run, scores=scores)
    if len(a.encode(result)) >= CHUNK - 500000:
        raise ValueError("Excessive prediction bytes")
    target = file(folder, j)
    if target.exists() or target.is_symlink():
        raise ValueError("New predictions need a fresh file")
    with target.open("xb") as handle:
        handle.write(a.encode(result))
    if stored(target) != result:
        raise ValueError("Scores changed after writing")
    print("Completed", k, j, elapsed, run["scores"], flush=True)


def collect(args, plan):
    if set(args.output.iterdir()) != {directory(args, k) for k in (0, 1)}:
        raise ValueError("Need two independent traversals")
    runs = [[], []]
    scores = {name: [] for name in a.POLICIES}
    for k in (0, 1):
        folder = directory(args, k)
        order = list(range(len(api.GROUPS)))
        if set(folder.iterdir()) != {file(folder, j) for j in order}:
            raise ValueError("Wrong group set")
        if k:
            order.reverse()
        for j in order:
            record = stored(file(folder, j))
            if set(record) != {"scores", "run"} or set(record["scores"]) != set(scores):
                raise ValueError("Wrong player set")
            runs[k].append(record["run"])
            for key, values in record["scores"].items():
                if len(values) != 2 * api.N:
                    raise ValueError("Incomplete group")
                if not k:
                    scores[key].extend(values)
                elif a.encode(values) != a.encode(part(scores[key], j)):
                    raise ValueError("Non-repeating scores")
    rows = api.questions()
    data = dict(ids=[[r["order"], r["id"]] for r in rows], scores=scores)
    api.check_runs(runs, plan, data)
    return rows, data, runs


def record(args, plan):
    rows, data, runs = collect(args, plan)
    cfg = api.config()
    stats = api.validate(data, cfg, rows)
    raw = a.encode(data)
    if len(raw) > api.MAX_BYTES:
        raise ValueError("Excessive logits")
    if args.action == "record":
        if api.RAW.is_symlink() or api.REPORT.exists() or api.REPORT.is_symlink():
            raise ValueError("Supply new report paths")
        p.cache.budget(api.RAW.parent, args.reserve_gb, api.MAX_BYTES + 500000)
        with api.RAW.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    receipt = dict(
        **stats,
        archive=digest(api.RAW),
        inputs=args.plan,
        rule=api.PIN,
        runs=runs,
        logits=cfg["logits"],
    )
    league.ensure(api.REPORT, receipt, verify=args.action == "verify")
    if a.encode(api.load(digest(api.REPORT))[1]) != raw:
        raise ValueError("Changed predictions on disk")
    print(digest(api.REPORT), receipt["decisions"], receipt["logits"], receipt["controls"])
