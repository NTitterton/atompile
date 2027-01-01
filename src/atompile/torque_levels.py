"""Compare static load paths on four drawings and five initial conditions.

Rows of the same wheel share a physical structure. Keep them together
across load levels, signs, prompt presentations and starting states.
"""

from __future__ import annotations

import json

import numpy as np

from . import balanced_cuts as old
from . import event_prompts as prompts
from . import second_rest as rest
from . import torque_bids as b

recipe, joined = old.recipe, old.joined
t, p = b.trial, b.p
NAME = "torque-levels"
DIRECTORY = joined.root(NAME)
PLANS = dict(
    test="rules-tested-torque",
    rules="rules-torque-bids",
    shape="rules-released-shape",
    rest="rules-second-rest",
    signs="rules-eight-signs",
    fixture="trim-service-plan",
    recipe="cut-recipe",
    panel="four-cuts-list",
    nominations="four-cuts-choices",
    four="four-cuts",
    steps="load-steps",
    released="released-shape",
    second="second-rest",
    examples="sign-examples",
    tokens="sign-tokens",
    fit="sign-fit",
    questions="torque-bids-questions",
    choices="torque-bids-choices",
    forces="tested-torque",
    result="torque-bids",
)
SIZES = dict(
    rotors=dict(geometry=2),
    cuts=dict(geometry=1),
    starts=dict(test=5),
    states=dict(history=2),
    paths=dict(history=24, test=320),
    loads=dict(test=320),
    levels=dict(test=40),
    training=dict(train=p.N),
    inputs=dict(test=28),
    questions=dict(bid=4, forecast=28),
    contexts=dict(test=b.CONTEXTS),
    readouts=dict(test=b.CONTEXTS * len(b.policy.order(False))),
    decisions=dict(forecaster=18 * 28, inspector=12 * 28),
    bids=dict(test=26 * 4),
    plans=dict(settings=len(PLANS)),
)
ARMS, GRID, LABELS = b.ARMS, b.GRID, p.LABELS
TRACKS = ("direct", "forecast")
ORIGINS = dict(A="original", B="shifted")
N = 10095


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Torque Levels manifest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != SIZES:
        raise ValueError("Changed torque table sizes")
    return db


def library(db):
    """Rebuild local drawings and topology using the two geometry tables."""
    (cut,) = joined.rows(db, "cuts", "geometry")
    if cut["sha256"] != recipe.PIN:
        raise ValueError("Unknown cut library")
    return recipe.from_tables(db, recipe.parse(cut["content"].encode()))


def starts(cfg, zeros):
    if set(zeros) != set(t.ARMS):
        raise ValueError("Need five initial records")
    for arm in t.ARMS:
        z = zeros[arm]
        yield dict(
            arm=arm,
            gear=cfg["arms"][arm],
            state_sha256=z["record"]["state_sha256"],
            energy_eV=z["record"]["energy_eV"],
            record_json=p.encode(z).decode(),
        )


def states(cfg, frames):
    if set(frames) != set(ORIGINS):
        raise ValueError("Expected the two starting shapes")
    for k, arm in ORIGINS.items():
        v = frames[k]
        if v.shape != (N, 6) or v.dtype != np.float64:
            raise ValueError("Expected one float64 coordinate and force per component")
        yield dict(
            arm=arm,
            gear=cfg["wheel"],
            state_sha256=cfg["states"][k],
            positions_angstrom=v[:, :3].tolist(),
            forces_eV_A=v[:, 3:].tolist(),
        )


def pair(db):
    """Return A and B in identical atom order as x,y,z in Å followed by Fx,Fy,Fz in eV/Å."""
    data = {}
    names = set()
    for row, (key, arm) in zip(joined.rows(db, "states", "history"), ORIGINS.items(), strict=True):
        names.add(row["gear"])
        if row["arm"] != arm or set(row) != {
            "arm",
            "gear",
            "state_sha256",
            "positions_angstrom",
            "forces_eV_A",
        }:
            raise ValueError("Wrong starting shape")
        st = rest.gear_states
        data[key] = st.array(N, st.packed(row), row["state_sha256"])
    if len(names) != 1 or np.array_equal(data["A"][:, :3], data["B"][:, :3]):
        raise ValueError("Expected two shapes of one gear")
    return data


def paths(cfg, raw, *, history=False):
    jobs = {
        k: v for k, v in t.jobs().items() if not history or v[0] in t.KNOWN and v[1] == b.HISTORY
    }
    if set(raw) != set(jobs):
        raise ValueError("Missing or extra signed trials")
    for key, (arm, peak) in jobs.items():
        row = raw[key]
        if (
            set(row["directions"]) != set(LABELS)
            or row["peak"] != peak
            or row["arm"] != arm
            or row["wheel"] != cfg["arms"][arm]
            or row["protocol"] != t.PIN
            or set(row) != {"protocol", "peak", "arm", "wheel", "directions", "start"}
        ):
            raise ValueError("Changed identifiers")
        for tag in LABELS:
            yield dict(
                arm=arm,
                gear=row["wheel"],
                peak_pN_nm=peak,
                sign=tag,
                start_sha256=row["start"],
                path_json=p.encode(row["directions"][tag]).decode(),
            )


def recover_paths(db, cfg, *, history=False):
    records = list(joined.rows(db, "paths", "history" if history else "test"))
    raw = {}
    for x in records:
        key = f"{x['arm']}-{x['peak_pN_nm']}"
        row = raw.setdefault(
            key,
            dict(
                arm=x["arm"],
                wheel=x["gear"],
                peak=x["peak_pN_nm"],
                start=x["start_sha256"],
                protocol=t.PIN,
                directions={},
            ),
        )
        row["directions"][x["sign"]] = json.loads(x["path_json"])
    if p.encode(list(paths(cfg, raw, history=history))) != p.encode(records):
        raise ValueError("Changed sign order, reference or path contents")
    return raw


def identification(cfg, arm, peak):
    return dict(
        arm=arm,
        gear=cfg["arms"][arm],
        peak_pN_nm=peak,
        known=peak == b.HISTORY and arm in t.KNOWN,
        bid_case=peak in GRID and arm in ARMS,
    )


def loads(cfg, scores):
    for key, (arm, peak) in t.jobs().items():
        rows = scores["directions"][key]
        misses = t.at_level(rows)["misses"]
        for tag in LABELS:
            r = rows[tag]
            back = r["back"] or {}
            yield dict(
                **identification(cfg, arm, peak),
                sign=tag,
                signed_pN_nm=peak if tag.endswith("+") else -peak,
                last_load_pN_nm=r["at"],
                status=r["status"],
                first_mdeg=r["first_mdeg"],
                along_mdeg=r["along_mdeg"],
                release=back.get("status"),
                max_A=back.get("max_A"),
                change_eV=back.get("change_eV"),
                returns=r["returns"],
                passed=r["passed"],
                reasons=misses.get(tag, []),
                saved_sha256=r["hashes"],
            )


def levels(cfg, scores):
    for arm, peak in t.jobs().values():
        row = scores["ratings"][arm][str(peak)]
        yield dict(
            **identification(cfg, arm, peak),
            **{k: v for k, v in row.items() if k != "misses"},
            misses=[tag for tag in LABELS if tag in row["misses"]],
            passed=row["passes"] == 8,
        )


def inputs(cases):
    for j, x in enumerate(cases):
        yield dict(id=j, arm=x["arm"], gear=x["name"], **x["inputs"])


def ids(track):
    if track not in TRACKS:
        raise ValueError("Unknown game")
    return [f"{track}-{i:02d}" for i in range(4 if track == "direct" else 28)]


def event(track, rows, i):
    labels = ids(track)
    if type(i) is not int or not 0 <= i < len(labels):
        raise ValueError("Question index out of range")
    intro = (
        "A pair of carbon gears weighs 121998151 mDa. Fix the hub. For each signed "
        "tooth pair apply 535 pN nm, increase to the stated magnitude in that direction "
        "and release. The gear must settle without damage, twist 20000 to 40000 "
        "millionths of a degree inclusive at the final load, and return to its starting "
        "shape on release. Each test starts from the original rest state.\n"
        "The first number on each line is torque in pN nm, followed by eight spring "
        "estimates in millionths of a degree in this order\n" + " ".join(LABELS) + "\n"
    )
    if track == "direct":
        indices = range(i, 28, 4)
        request = (
            "Bid one listed torque. Earn that torque if all eight tests pass there, "
            "otherwise earn zero. You can abstain with 0. Maximize credited torque. "
            "Return a JSON object with id and the integer torque_pN_nm."
        )
    else:
        indices = (i,)
        request = (
            "Estimate the pass probability of each test. Return a JSON object with "
            "id and probabilities, an array of eight values from 0 to 1 in the stated order."
        )
    estimates = "\n".join(f"{GRID[j // 4]} " + " ".join(map(str, rows[j])) for j in indices)
    return dict(id=labels[i], prompt=intro + estimates + "\n" + request)


def questions(split, cases):
    """Recreate the public AtomBench prompt files and check both hashes."""
    key = "torque_" + split
    role = prompts.definition(key).role
    angles = [x["inputs"]["estimate_udeg"] for x in cases]
    return prompts.recover(
        key, (prompts.fields(key, event(role, angles, i), i) for i in range(len(ids(role))))
    )


def contexts(cases):
    """The actual GPT-OSS query text, including all eight answer-free markers."""
    for j, x in enumerate(cases):
        v = x["inputs"]
        for shift in p.SHIFTS:
            points = [(LABELS[k], v["estimate_udeg"][k]) for k in p.sequence(shift)]
            lines = "\n".join(f"{key} {angle:05d}" for key, angle in points)
            text = (
                f"H16 gear. Pair mass {v['mass_mDa']:09d} mDa. Torque {v['nominal_pN_nm']:04d} pN nm. Separate static tests.\n"
                "Each signed load must settle without damage, twist 20000 through 40000 millionths of a degree in that direction and recover on release.\n"
                f"Spring estimates in millionths of a degree by signed tooth pair\n{lines}\n"
                "Answer 1 if the load passes its test, 0 otherwise."
            )
            markers = "".join(f" Q{key} {angle:05d}=" for key, angle in points)
            yield dict(id=j, shift=shift, prompt=text + markers)


def readouts(blocks):
    for i, g in enumerate(b.GROUPS):
        scores = b.arrays(blocks[str(i)], i)
        for player in b.policy.order(False):
            for j, r in enumerate(scores[player]):
                yield dict(
                    player=player,
                    id=g.start + j // len(p.SHIFTS),
                    shift=p.SHIFTS[j % len(p.SHIFTS)],
                    logits=r.tolist(),
                )


def recover(db):
    rows = joined.rows(db, "readouts", "test")
    blocks = {}
    for i, g in enumerate(b.GROUPS):
        group = {}
        for key in b.policy.order(False):
            out = []
            for j in range(g.start, g.stop):
                for shift in p.SHIFTS:
                    r = next(rows, None)
                    if (
                        not r
                        or r["player"] != key
                        or r["id"] != j
                        or r["shift"] != shift
                        or len(r["logits"]) != 2 * p.COLS
                    ):
                        raise ValueError("Reassigned torque score")
                    out.append(r["logits"])
            group[key] = np.array(out, dtype="<f4")
        blocks[str(i)] = b.tobytes(group, i)
    if next(rows, None) is not None:
        raise ValueError("Trailing torque scores")
    return blocks


def decisions(role, cases, votes):
    k = dict(forecaster="probabilities", inspector="inspector")[role]
    for player, batch in sorted(votes[k].items()):
        for j, (q, v) in enumerate(zip(cases, batch, strict=True)):
            yield dict(player=player, id=j, gear=q["name"], values=v)


def bids(cfg, votes, grade):
    for player, line in sorted(votes["bids"].items()):
        for arm in ARMS:
            paid = grade["results"][player]["credited"][arm]
            offer = line[arm]
            yield dict(
                player=player,
                arm=arm,
                gear=cfg["arms"][arm],
                offer_pN_nm=offer,
                credit_pN_nm=paid,
                abstained=offer == 0,
                failed=offer != 0 and paid == 0,
            )


def replay(db):
    """Recover every signed path, forecast, offer and payment without running a simulator."""
    from . import torque_replay

    return torque_replay.run(db)
