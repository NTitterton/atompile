"""Matched two-edit repair sessions. Only verified numeric actions enter the simulator."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np
import torch

from atompile.fetch import digest

from . import features as ft
from . import game as g
from . import league, policy
from . import program as p

CONFIG = g.ROOT / "configs/repairs.json"
PIN = "cf24737e3e81107ed7203d57ae081e89787cbb5699e1d7b07252175111a52167"
ROOT = Path("runs/repairs")
SOURCE = Path(__file__)
LANGUAGE = ("readings", "blind")
N_STEPS = 2


@lru_cache(maxsize=1)
def plan():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed repair plan")
    cfg = json.loads(CONFIG.read_bytes())
    if cfg["rivals_sha256"] != g.PIN or cfg["edits"] != N_STEPS:
        raise ValueError("Unexpected inherited rules")
    return cfg


def size():
    return plan()["sessions"]["per_opening"] * len(g.openings())


def assignment(index):
    if type(index) is not int or not 0 <= index < size():
        raise ValueError("Unknown repair session")
    start = g.openings()[index % len(g.openings())]
    local, public = g.draw(plan()["sessions"]["seed"], index, count=2)
    # The hidden installation shares only the two requested duty parameters.
    return start, local, replace(public, pitch=local.pitch, load=local.load)


def order(index):
    n = len(g.openings())
    arms = list(plan()["arms"])
    if (index % n + index // n) % 2:
        arms[:2] = reversed(arms[:2])
    return arms


def query(arm, index, step, parent, stress, rows):
    cfg = plan()["model"]
    if arm not in LANGUAGE or step not in range(N_STEPS):
        raise ValueError("Unexpected prompt request")
    prompt = p.describe(parent, stress, rows if arm == "readings" else None)
    return dict(
        model=cfg["name"],
        prompt=prompt + "\nMy 18-digit code is ",
        seed=cfg["seed"] + (index * N_STEPS + step) * 6,
        **cfg["parameters"],
    )


def validate(record):
    if set(record) != {"code", "prompt_tokens", "completion_tokens", "vocabulary"} or (
        type(record["prompt_tokens"]) is not int
        or record["prompt_tokens"] <= 0
        or record["completion_tokens"] != 6
        or not isinstance(record["vocabulary"], str)
        or len(record["vocabulary"]) != 64
        or set(record["vocabulary"]) - set("0123456789abcdef")
    ):
        raise ValueError("Invalid generation receipt")
    return str(p.Edit.parse(record["code"]))


def idle(metrics):
    """Submit at most one call at a time and only to an idle local engine."""
    values = {"running": [], "waiting": []}
    for line in metrics.splitlines():
        for key, rows in values.items():
            if line.startswith("vllm:num_requests_" + key + "{"):
                rows.append(float(line.split()[-1]))
    if any(
        not rows or any(not math.isfinite(x) or x < 0 for x in rows) for rows in values.values()
    ):
        raise ValueError("Unexpected server counters")
    return not any(sum(x) for x in values.values())


class Responder:
    def __init__(self, client, revision):
        cfg = plan()["model"]
        ids = [r["id"] for r in client.get("/v1/models").raise_for_status().json()["data"]]
        if revision != cfg["revision"] or ids != [cfg["name"]]:
            raise ValueError("Expected the pinned local model")
        self.client = client

        self.name = cfg["name"]
        self.words = self.tokens("".join(f"{i:03}" for i in range(61)), False)
        if len(self.words) != 61 or len(set(self.words)) != 61:
            raise ValueError("Expected one distinct token per three-digit number")

    def tokens(self, text, add):
        q = dict(model=self.name, prompt=text, add_special_tokens=add)
        return self.client.post("/tokenize", json=q).raise_for_status().json()["tokens"]

    def __call__(self, body):
        context = self.tokens(body["prompt"], True)
        n = len(context)
        if n == 0 or body["model"] != self.name:
            raise ValueError("Missing input or wrong model")
        pieces = []
        for i, axis in enumerate(p.domains()):
            while not idle(self.client.get("/metrics").raise_for_status().text):
                time.sleep(20)
            allowed = [self.words[v] for v in axis]
            req = dict(
                body,
                prompt=list(context),
                seed=body["seed"] + i,
                allowed_token_ids=allowed,
                add_special_tokens=False,
                return_token_ids=True,
                stream=False,
            )
            doc = self.client.post("/v1/completions", json=req).raise_for_status().json()
            (choice,) = doc["choices"]
            (token,) = choice["token_ids"]
            if (
                doc["model"] != self.name
                or token not in allowed
                or choice["finish_reason"] != "length"
                or choice["text"] != f"{self.words.index(token):03d}"
                or doc["usage"]["prompt_tokens"] != n + i
                or doc["usage"]["completion_tokens"] != 1
            ):
                raise ValueError("Unexpected local token, count or model")
            context.append(token)
            pieces.append(choice["text"])
        code = "".join(pieces)
        if self.tokens(body["prompt"] + code, True) != context:
            raise ValueError("The tokenizer changed at a field boundary")
        return dict(
            code=code,
            prompt_tokens=n,
            completion_tokens=len(pieces),
            vocabulary=code_hash(self.words),
        )


def local_client():
    return httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, timeout=540)


@lru_cache(maxsize=1)
def supervised():
    seed = g.settings()["training"]["seeds"][0]
    actor, _ = policy.initialize(seed)
    policy.supervise(actor, ft.training(), seed)
    return actor.eval().requires_grad_(False)


def control(arm, index, step, parent, stress, records):
    if arm == "rule":
        tokens = ft.encoding(parent.program, g.openings()[5].program)
    elif arm == "local":
        codes = torch.tensor([ft.encoding(parent.program, parent.program)[:2]])
        probs = policy.local(codes)
        rng = np.random.default_rng([plan()["controls"]["seed"], index, step])
        tokens = [int(policy.quantiles(x, rng.random(1))[0]) for x in probs]
    elif arm == "supervised":
        x, y, _ = policy.observe([parent], [stress], [records])
        scores = supervised()(x, y)
        tokens = [int(s.argmax(1)[0]) for s in scores]
    else:
        raise ValueError("Unknown repair policy")
    # This placeholder never determines an edit. No baseline receives diagnosis credit.
    return str(p.Edit.from_tokens(0, tokens))


def code_hash(body):
    return hashlib.sha256(json.dumps(body, allow_nan=False, sort_keys=True).encode()).hexdigest()


def answer(path, body, responder):
    check = code_hash(body)
    if not path.exists():
        if responder is None:
            raise ValueError("Missing inference result")
        result = responder(body)
        validate(result)
        league.store(path, dict(request=check, answer=result))
    d = league.restore(path)
    if set(d) != {"request", "answer"} or d["request"] != check:
        raise ValueError("A different request was used")
    validate(d["answer"])
    return d["answer"]


def identity():
    return dict(
        plan=PIN, game=league.identity(), policy=digest(SOURCE), language=digest(Path(p.__file__))
    )


def consistent(stamp, *, live):
    if live and stamp != identity():
        raise ValueError("A session must stay on one simulator")
    league.consistent(stamp["game"])
    if {k: v for k, v in stamp.items() if k != "game"} != {
        k: v for k, v in identity().items() if k != "game"
    }:
        raise ValueError("Changed repair source")


def measurement(pool, path, build, stress, mode, *, stamp):
    if not path.exists():
        if pool is None:
            raise ValueError("Missing launch measurements")
        r = g.matches(pool, [build], [stress], mode)[0]
        league.store(
            path, dict(build=build.program, stress=stress.vector, mode=mode, stamp=stamp, results=r)
        )
    d = league.restore(path)
    if (
        d["build"] != build.program
        or d["stress"] != stress.vector
        or d["mode"] != mode
        or d["stamp"] != stamp
    ):
        raise ValueError("Measurements are for another trial")
    return g.check(build, stress, mode, d["results"])


def choice(candidates):
    scores = [g.grade(r) for b, r in candidates]
    i = max(range(len(scores)), key=scores.__getitem__)
    return dict(choice=i, build=candidates[i][0].program, scores=scores)


def session(root, index, pool=None, responder=None):
    parent, stress, _ = assignment(index)
    path = root / "fit" / f"session-{index:03}"
    stamp_file = path / "origin.json.gz"
    if not stamp_file.exists():
        if pool is None:
            raise ValueError("Missing initial receipt")
        league.store(stamp_file, identity())
    stamp = league.restore(stamp_file)
    consistent(stamp, live=pool is not None)
    mode = plan()["select"]
    opening = measurement(pool, path / "initial.json.gz", parent, stress, mode, stamp=stamp)
    records = {}
    for arm in order(index):
        ends = [(parent, opening)]
        moves = []
        for step in range(N_STEPS):
            b, r = ends[-1]
            data = None
            if arm in LANGUAGE:
                q = query(arm, index, step, b, stress, r)
                data = answer(path / f"{arm}-{step}.answer.json.gz", q, responder)
                code = data["code"]
            else:
                code = control(arm, index, step, b, stress, r)
            action = p.Edit.parse(code)
            new = action.apply(b)
            # An unchanged edit still spends the attempt. Reuse its current measurement.
            after = (
                r
                if new == b
                else measurement(
                    pool, path / f"{arm}-{step}.trial.json.gz", new, stress, mode, stamp=stamp
                )
            )
            moves.append(
                dict(
                    used=code,
                    changed=new != b,
                    build=new.program,
                    diagnosis=p.diagnosis(r),
                    generation=data,
                    pass_count=g.report(after)["passed"],
                )
            )
            ends.append((new, after))
            if pool is not None:
                print(index, arm, step + 1, "changed", new != b, flush=True)
        records[arm] = dict(**choice(ends), turns=moves)
    return dict(
        index=index,
        parent=parent.program,
        stress=stress.vector,
        grade=g.grade(opening),
        arms=records,
        origin=stamp,
    )
