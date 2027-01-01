"""Rebuild the score conversion study from two authenticated logit archives."""

from __future__ import annotations

import argparse
import gzip
import runpy
from pathlib import Path

import numpy as np

from atombench.files import digest as fingerprint
from atombench.files import encode
from atompile import edit_readout as study
from atompile import repair_orders as orders
from atompile.fetch import digest
from scripts.workshop import first_check as first

c, p, g = study.c, study.p, study.grades
CONFIG = Path("configs/edit-readout.json")
PIN = "e3ceb099f47e6de397b1fcb94b575d93a118807e034c32d8bd14165a6875973b"
OUT = Path("reports/edit-readout.json")
RAW = Path("reports/edit-readout.json.gz")
CHECKPOINT = "gpt-oss"


def settings():
    config = c.bound(CONFIG, PIN)
    if (
        tuple(config["phases"]) != study.PHASES
        or tuple(config["formats"]) != study.FORMATS
        or tuple(config["policies"]) != study.POLICIES
        or tuple(config["seeds"]) != p.SEEDS
        or config["drawings"] != study.N
        or config["moves"] != study.D
    ):
        raise ValueError("Unexpected comparison")
    for file, sha in config["sources"].items():
        path = Path(file)
        if path.is_symlink() or digest(path) != sha:
            raise ValueError("Changed source " + file)
    return config


def public_scores(config, words, data):
    """Recreate the exact responses and align all 48 float32 scores per draft."""
    doc = c.bound(g.SCORE, config["sources"][str(g.SCORE)])
    model = CHECKPOINT
    source = g.archive.open_record(model, doc["predictions"][model])
    _, plan, blocks = source
    rows = runpy.run_path("examples/benchmark/events.py")["packet"](g.TASK)[2]
    split = study.SPLIT
    if any(
        f"original drawing is {word}." not in q["prompt"]
        for word, q in zip(words, rows, strict=True)
    ):
        raise ValueError("Public prompt drawing order mismatch")
    if tuple(map(str, range(study.D))) != g.d.markers(split).options:
        raise ValueError("Unrecognized edit tokens")
    answers = g.series(split, rows, {model: source})
    scored = doc["events"][g.TASK]["players"]
    expected = {}
    for key, blob in answers.items():
        if fingerprint(blob) != scored[key]["sha256"]:
            raise ValueError("Changed public decision")
        expected[key.split("/")[1]] = np.asarray(
            first.f.proposals(data, blob, "move"), dtype=np.uint8
        )
    items = g.archive.prompt(model)["tasks"][split]["blocks"]
    raw = {}
    for name in g.d.players(plan, split, model):
        values = []
        for i, (start, end) in enumerate(items):
            packed = blocks[g.archive.part_name(split, i)][name]
            values.append(c.unpacked(packed["values"], "<f4", g.d.shape(split, end - start))[:, 0])
        raw[name] = np.concatenate(values)
        if not np.array_equal(raw[name].argmax(1), expected[name]):
            raise ValueError("Direct logits did not yield the recorded response")
    return raw, expected


def history_scores(config, seen, words, picks, backwards):
    """Restore the same historical estimates and pre-conversion logits."""
    old = orders.settings()
    family = orders.near.settings()
    if config["sources"][str(p.PICKS)] != old["players"]:
        raise ValueError("Unmatched archive")
    prior = np.empty((p.EVAL, study.D), np.int64)
    players = c.read_archive(c.bound(p.PICKS, old["players"])["archive"])["observed"]
    fitted = c.dev.deploy(c.bound(p.DEV, family["training"]))
    raw = {name: np.empty_like(prior, dtype=np.float32) for name in ("base", *c.ARMS)}
    for i in reversed(c.GROUPS) if backwards else c.GROUPS:
        sl = p.group(i, False)
        group = c.unpack(players[str(i)])
        prior[sl] = fitted.predict(words[sl], seen[sl])[0]["margin"]
        raw["base"][sl] = group["base"][:, : study.D]
        for tag in c.ARMS:
            raw[tag][sl] = group["designer-" + tag]
            got = c.a.policy(raw[tag][sl], raw["base"][sl], prior[sl]).log.argmax(1)
            if not np.array_equal(got, picks[tag][sl]):
                raise ValueError("Changed inspection seed choice")
    if not np.array_equal(prior.argmax(1), picks["margin"]) or not np.array_equal(
        raw["base"].argmax(1), picks["base"]
    ):
        raise ValueError("Changed historical or frozen choice")
    return raw, prior


def predict(raw, phase, prior, backwards):
    values = {k: np.empty(study.N, dtype=np.uint8) for k in study.POLICIES}
    delta = np.empty_like(prior, dtype=np.float64)
    for i in reversed(c.GROUPS) if backwards else c.GROUPS:
        sl = p.group(i, False)
        batch = np.stack([raw[f"{phase}-{seed}"][sl] for seed in p.SEEDS])
        choices, adjustment = study.policies(batch, raw["base"][sl], prior[sl])
        for key in values:
            values[key][sl] = choices[key]
        delta[sl] = adjustment
    return values, delta


def evaluate(backwards=False):
    cfg = settings()
    panel, seen, picks = c.verify_picks(
        orders.near.settings()["panel"], orders.settings()["players"]
    )
    words = panel["drafts"]
    inspection = picks["observed"]["designer"]
    native, prior = history_scores(cfg, seen, words, inspection, backwards)
    data = first.f.game.load()
    public, submitted = public_scores(cfg, words, data)
    plans = {}
    order = [(fmt, phase) for fmt in study.FORMATS for phase in study.PHASES]
    for fmt, phase in order[::-1] if backwards else order:
        raw = public if fmt == "public" else native
        choices, delta = predict(raw, phase, prior, backwards)
        actual, expected = (
            (choices["vote"], submitted[phase])
            if fmt == "public"
            else (choices["combined"], inspection[phase])
        )
        if not np.array_equal(actual, expected):
            raise ValueError("Changed original submission")
        plans[f"{fmt}/{phase}"] = choices, delta
    panel = study.align(data["drafts"], first.panels(data), words, seen)
    truth = study.outcomes(panel)
    historical = prior.argmax(1).astype(np.uint8)
    archive = {}
    results = {}

    def record(tag, act):
        pair = study.score(truth, act, historical)
        if sum(g.wins(panel, act.tolist())) != pair["strict"]:
            raise ValueError("Independent win count failed")
        archive[tag] = dict(moves=c.packed(act))
        results[tag] = pair

    record("history", historical)
    for key, raw in (("public", public), ("inspection", native)):
        record(key + "/base", raw["base"].argmax(1).astype(np.uint8))
    for label, (choices, delta) in plans.items():
        for rule, act in choices.items():
            record(label + "/" + rule, act)
        offsets = study.offsets(prior, delta, truth[0], choices["combined"], backwards)
        archive[label + "/combined"]["shifts"] = offsets
        results[label + "/combined"]["offsets"] = study.summarize(offsets)
    if len(archive) != 33 or [
        results[k]["strict"]
        for k in ("history", "public/league/vote", "inspection/league/combined")
    ] != [203, 67, 193]:
        raise ValueError("Changed controls")
    raw = encode(archive)
    return encode(
        dict(
            version=cfg["version"],
            protocol=PIN,
            model=digest(Path(study.__file__)),
            reader=digest(Path(__file__)),
            archive=fingerprint(raw),
            drawings=study.N,
            policies=results,
        )
    ), raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify"))
    args = parser.parse_args()
    fresh = args.mode == "record"
    if any(f.is_symlink() or f.exists() == fresh for f in (OUT, RAW)):
        parser.error("Use two new files for record or the original files for verify")
    report, raw = evaluate(not fresh)
    if fresh:
        with RAW.open("xb") as stream:
            stream.write(gzip.compress(raw, mtime=0, compresslevel=6))
        with OUT.open("xb") as stream:
            stream.write(report)
    if (
        OUT.stat().st_size != len(report)
        or OUT.read_bytes() != report
        or RAW.stat().st_size > 2_000_000
    ):
        parser.error("Changed readout summary")
    with gzip.open(RAW, "rb") as stream:
        if stream.read(len(raw) + 1) != raw:
            parser.error("Changed readout archive")
    print("33 decisions per draft, six sets of offsets", fingerprint(report), fingerprint(raw))


if __name__ == "__main__":
    main()
