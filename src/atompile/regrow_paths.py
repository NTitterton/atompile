"""Read the Regrow decision histories without a language model or a spring solve.

The compressed archive contains every attempted change including rejections.
This recovers the physical drawings and the charges to each player. The more
expensive solver replay also checks which menus and responses were possible.
"""

from __future__ import annotations

from pathlib import Path

from nanollm.workshop import regrow_sim as sim

from .fetch import digest

m = sim.m
r = sim.r
MODEL = "45312ba2e0afb58a03e8ab9f45c0047a570bba70dd5fa7b1160cae2debaaa93a"


def store_once(d, k, v):
    if r.c.encode(d.setdefault(k, v)) != r.c.encode(v):
        raise ValueError("Different answers for identical inputs")


def choices(archive, plan, skip):
    """Replay each trajectory independently and then check joint accounting.

    Return both the report and the unique observations in first-use order so
    GPU verification can put all the original questions through a new prefill.
    """
    if set(archive) != {"paths", "queries", "batches"}:
        raise ValueError("Unexpected record")
    lineup = sim.trials(plan)
    routes = archive["paths"]
    if set(lineup) != set(routes):
        raise ValueError("Expected one path per player and initial drawing")
    cache = sim.Cache()
    rules = m.Registered(plan["ridge"])
    uses = {}
    for name, t in lineup.items():
        rows = routes[name]
        if not isinstance(rows, list) or not 1 <= len(rows) <= m.BUDGET:
            raise ValueError("Missing or excessive rounds")
        for i, row in enumerate(rows):
            menu = row["menu"]
            if i == 0 and menu != plan["initial"][t.start]:
                raise ValueError("Changed opening")
            store_once(cache.offers, t.key, menu)
            skip.check(t.body, menu)
            obs = t.options(menu)
            decision = None
            if obs is not None:
                answer = None
                if t.policy in m.MODELS:
                    key = m.question(obs)
                    answer = archive["queries"].get(key)
                    if answer is None:
                        raise ValueError("No matching model scores")
                    uses[(i, name)] = (key, obs)
                decision = m.decide(t.policy, obs, rules, answer)
                for ch, value in zip(decision["letters"], row["results"], strict=True):
                    key = menu["options"][m.drawings.action(ch)]["carbon_sha256"]
                    store_once(cache.answers, key, value)
            t.advance(menu, decision, row["results"])
            if r.c.encode(t.steps[-1]) != r.c.encode(row):
                raise ValueError("Changed decision or retention")
        if not t.closed:
            raise ValueError("Missing trajectory tail")
    unique = {}
    for i in range(m.BUDGET):
        need = []
        for name in lineup:
            if (i, name) not in uses:
                continue
            key, obs = uses[i, name]
            if key not in unique:
                need.append(key)
            store_once(unique, key, obs)
        if need:
            cache.groups.append(dict(turn=i + 1, questions=need))
    if set(unique) != set(archive["queries"]) or r.c.encode(cache.groups) != r.c.encode(
        archive["batches"]
    ):
        raise ValueError("Extra inference or incorrect query order")
    cache.predictions = archive["queries"]
    return sim.finish(lineup, cache), list(unique.values())


def report(log, measured, decoder):
    return dict(
        version="regrow-choices-v1",
        **sim.source(),
        model=MODEL,
        reader=digest(Path(__file__)),
        decoder=decoder,
        history=r.q.fingerprint(log),
        **measured,
    )


def recover(archive, receipt, *, decoder=None):
    plan, skip = sim.setup()
    answer, obs = choices(archive, plan, skip)
    expected = report(archive, answer, decoder if decoder is not None else receipt["decoder"])
    if r.c.encode(expected) != r.c.encode(receipt):
        raise ValueError("Different selection record")
    return obs


def read(seal, *, source=r.REPORT, paths=r.PATHS, decoder=None):
    if source.is_symlink() or digest(source) != seal:
        raise ValueError("Expected the frozen nominations")
    archive = r.q.read(paths)
    receipt = r.read(source)
    if r.q.fingerprint(archive) != receipt["history"]:
        raise ValueError("Different history")
    return archive, receipt, recover(archive, receipt, decoder=decoder)


def drawings(plan, archive, start, policy):
    """Return the deletion list at the start and after each round of a checked log."""
    if start not in m.STARTS or policy not in m.ALL:
        raise ValueError("Unknown path")
    parent = plan["starts"][start]
    yield list(parent["body_carbons"])
    for row in archive["paths"][start + "." + policy]:
        menu = row["menu"]
        if parent["carbon_sha256"] != menu["carbon_sha256"]:
            raise ValueError("Different parent")
        if (letter := row["kept"]) is not None:
            ids = m.drawings.apply({**parent, **menu}, letter)
            k = menu["options"][m.drawings.action(letter)]["carbon_sha256"]
            parent = dict(parent, body_carbons=ids, carbon_sha256=k)
        yield list(parent["body_carbons"])
