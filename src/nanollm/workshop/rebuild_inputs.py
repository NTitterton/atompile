"""Join training examples and seal a single conditional edit.

Only the installation and the eight observed first-draft verdicts are inputs to
the language players. The draft and candidate screening panels are separate
jobs, each tied to the digest of a different published decision.
"""

from __future__ import annotations

from dataclasses import asdict

from atompile import rebuild_game as game
from atompile import shim_game
from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import league

from . import rebuild as r


def readings(root, panel, *, emit=None):
    """Recheck the full physical receipts for this panel without writing or integrating."""
    seal = digest(r.PREREQUISITES[panel]) if panel in r.PREREQUISITES else None
    record, labels = r.run(root, panel, seal=seal, emit=emit)
    if panel in r.PUBLISHED:
        league.ensure(r.PUBLISHED[panel], record, verify=True)
    return record, labels


def observation(site, label):
    x = asdict(site)
    options = game.menu(x)
    if [list(b.values()) for b in options] != [b.vector for b in r.menu(site)]:
        raise ValueError("Different public and simulator menus")
    return x, game.binary(label["passed"], (8,)).tolist()


def game_row(stage, i, site, draft, labels):
    x, bits = observation(site, draft)
    options = game.menu(x)
    passed = [q["passed"] for q in labels]
    row = dict(
        id=f"{stage}.{i:04d}",
        stage=stage,
        source_id=f"train.{r.SOURCE_IDS[i]:04d}" if stage == "train" else None,
        installation=x,
        machines=options,
        candidate=game.candidates(options),
        feedback=bits,
        prompt=game.prompt(x, bits),
        passed=passed,
        score=game.scores(passed).tolist(),
        work=[q["work"] for q in labels],
    )
    return game.validate(row, stage, i)


def assemble(old, additional):
    """Match Shims E, A and D to the first three machines with exact physical inputs."""
    if r.SOURCE_IDS != game.SOURCES or len(old) != 1536 or len(additional) != len(game.SOURCES):
        raise ValueError("Incomplete training input")
    result = []
    for i, (site, j, more) in enumerate(
        zip(r.sites()["train"], r.SOURCE_IDS, additional, strict=True)
    ):
        supplied = old[j]
        if (
            supplied["stage"] != "train"
            or supplied["id"] != f"train.{j:04d}"
            or supplied["installation"] != asdict(site)
            or len(more) != 4
            or [supplied["machines"][k] for k in r.ORIGINAL] != game.menu(asdict(site))[:3]
        ):
            raise ValueError("Changed Shims training game or order")
        previous = [
            dict(passed=supplied["passed"][k], work=supplied["work"][k]) for k in r.ORIGINAL
        ]
        result.append(game_row("train", i, site, previous[0], previous + more))
    return result


def training(root, original=shim_game.DIRECTORY):
    prior = list(shim_game.training(original, sha256=r.settings()["manifest"]))
    _, new = readings(root, "train")
    return assemble(prior, new)


def observations(rows):
    return [(q["installation"], q["feedback"]) for q in rows]


def drafts(root):
    _, labels = readings(root, "opening")
    return [observation(s, row[0]) for s, row in zip(r.sites()["opening"], labels, strict=True)]


def join(opening, screen):
    return [
        game_row("screen", i, s, first[0], first + second)
        for i, (s, first, second) in enumerate(zip(r.sites()["test"], opening, screen, strict=True))
    ]


def screened(root):
    _, opening = readings(root, "opening")
    _, screen = readings(root, "screen")
    return join(opening, screen)


def deployment(rows, choices):
    """Apply one rule to all precommitted proposals, including the feedback diagnostic.

    Proposal indices are zero-based letters. Installation indices count the
    original draft as zero and letters as one through six.
    """
    if not rows or any(q["stage"] != "screen" for q in rows):
        raise ValueError("Use only screening measurements to decide what to install")
    n = len(rows)
    selected = [game.retained(q).tolist() for q in rows]
    draws = observations(rows)
    if choices["observations"] != fingerprint(draws):
        raise ValueError("The proposals are for a different set of drafts")
    if set(choices["controls"]) != set(game.METHODS):
        raise ValueError("Missing proposed control")
    keep = {}
    for variant in ("observed", "swapped"):
        policies = choices[variant]["choices"]
        if variant == "observed":
            policies = {**policies, **choices["controls"]}
        group = {}
        for key, indices in policies.items():
            tester = key.endswith("-tester")
            if len(indices) != n or any(
                type(k) is not int or k not in range(8 if tester else 6) for k in indices
            ):
                raise ValueError("Wrong number or range of proposed actions")
            if not tester:
                group[key] = [outcome[j] for outcome, j in zip(selected, indices, strict=True)]
        keep[variant] = group
    retry = sum(not all(bits) for _, bits in draws)
    return dict(installed=keep, retained=selected, retries=retry, launches=8 * (n + retry))


def binding():
    return dict(protocol=r.PIN, schedule=r.schedule("test"), training=digest(r.TRAIN))


def proposed():
    return dict(**binding(), fit=digest(r.FIT), opening=digest(r.OPENING))


def seal(rows, choices):
    if any(choices[k] != v for k, v in proposed().items()):
        raise ValueError("Unexpected draft or fit")
    return dict(
        **proposed(),
        choices=digest(r.CHOICES),
        screen=digest(r.SCREEN),
        **deployment(rows, choices),
    )
