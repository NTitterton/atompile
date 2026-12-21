"""Look up an approximation from static fields before running a fresh direct test."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile import resources

from . import fast_estimates as fe
from . import turn_arrays as ta

TABLE = resources.DRIVE_PREVIEW.with_name("fast-turns.parquet")
PIN = "92311f52a9cbe701d62351b1c5653521a37cb94b0d6bcfd6b0d2373c22e66d77"
WARNING = "Approximate motion on static fields. Check promising mounts with a direct simulation."


SCREENS = {
    "interpolated": (TABLE, PIN),
    "log-energy": (
        TABLE.with_name("log-turns.parquet"),
        "511f737a4622c7990f499ff38f8a63314e23800a89a9397b79bb1f113feea3d6",
    ),
}


def grid(method="interpolated"):
    if method not in SCREENS:
        raise ValueError("Unknown contact interpolation")
    table, pin = SCREENS[method]
    return fe.Estimates.load(table, sha256=pin)


@dataclass(frozen=True)
class Mounting:
    mesh: str
    load: int
    pitch: int
    support: int
    poses: np.ndarray

    @classmethod
    def read(cls, brief):
        x, y, k = brief.points.T
        data = np.stack((fe.cf.spans(brief.mesh)[x], fe.cf.AXIAL[y], np.take(fe.cf.CLOCKS, k)), 1)
        return cls(brief.mesh, brief.load, brief.pitch, brief.support, data)


def decisions(rows, method="interpolated"):
    questions = [fe.encoding.parse(r["prompt"]) for r in rows]
    idx = grid(method).choose(questions)
    return {r["id"]: ta.CODES[int(j)] for r, j in zip(rows, idx, strict=True)}


def failures(z, limit):
    status, _, _, phase, ratio, support, gap, error, work = z
    if status != 3:
        return [fe.ft.STATES[int(status)]]
    return [
        k
        for k, bad in dict(
            phase=phase > 0.30,
            ratio=abs(ratio - 1) > 0.05,
            support=support > limit,
            clearance=gap < 0.68,
            work_balance=error > 0.005 or work < 0 or work > 1 + 2 * error + 1e-8,
        ).items()
        if bad
    ]


def detail(z, limit):
    status = int(z[0])
    reason = failures(z, limit)
    data = {
        k: (None if status == 0 or (status != 3 and k == "delivery_fraction") else float(v))
        for k, v in zip(fe.VALUES, z[1:], strict=True)
    }
    return dict(
        status=fe.ft.STATES[status],
        failed=reason,
        credit=0.0 if reason else data["delivery_fraction"],
        **data,
    )


def rank(q, *, code=None, top=3, method="interpolated"):
    if type(top) is not int or not 1 <= top <= ta.N or (code is not None and code not in ta.CODES):
        raise ValueError("Choose a legal code or a number of results from 1 to 75")
    table = grid(method)
    z, limit = table.lookup([q])
    ok = fe.passed(z, limit)[0]
    scores = (z[0, ..., -1] * ok).mean(-1)
    order = np.argsort(-scores.round(10), kind="stable")
    keys = order[:top] if code is None else [ta.CODES.index(code)]
    poses = q.poses
    rows = []
    for i in keys:
        d, h, t = poses[i]
        trials = {name: detail(row, q.support) for name, row in zip(ta.CASES, z[0, i], strict=True)}
        if not np.array_equal(ok[i], [not v["failed"] for v in trials.values()]):
            raise ValueError("Different estimated verdicts")
        rows.append(
            dict(
                code=ta.CODES[i],
                span_angstrom=float(d),
                axial_angstrom=float(h),
                clock=int(t),
                estimated_delivery=float(scores[i]),
                estimated_passes=int(ok[i].sum()),
                trials=trials,
            )
        )
    return dict(
        warning=WARNING,
        mesh=q.mesh,
        load_pn_nm=q.load,
        pitch_ps=q.pitch,
        support_nn=q.support,
        method=method,
        estimates=SCREENS[method][1],
        menu_size=ta.N,
        any_credit=int((scores > 0).sum()),
        all_pass=int(ok.all(-1).sum()),
        ranked=rows,
    )


def configure(sub):
    command = sub.add_parser(
        "estimate", help="Rank 75 placements by approximate motion on static fields"
    )
    source = command.add_mutually_exclusive_group()
    source.add_argument("--request", type=Path, help="Placement JSON as in turns simulate")
    source.add_argument("--index", type=int, default=1, help="Printed request number from 1 to 960")
    source.add_argument("--prompt", type=Path, help="One printed placement request")
    command.add_argument(
        "--method",
        choices=tuple(SCREENS),
        default="interpolated",
        help="Use the original field or interpolate logarithmic energy with force derivatives",
    )
    select = command.add_mutually_exclusive_group()
    select.add_argument(
        "--top", type=int, default=3, help="Number of ranked estimates from 1 to 75"
    )
    select.add_argument("--code", help="Report just one three-digit placement code")
    command.add_argument(
        "--json", action="store_true", help="Include measurements for every stress"
    )


def run(args):
    from . import turn_exam, turn_live

    if args.request:
        if args.request.stat().st_size > 8192:
            raise ValueError("Expected a placement brief under 8 KiB")
        q = Mounting.read(turn_live.request(args.request.read_bytes()))
    elif args.prompt:
        q = fe.encoding.parse(args.prompt.read_text(encoding="utf8").rstrip("\r\n"))
    else:
        if not 1 <= args.index <= ta.SIZES["test"]:
            raise ValueError("Choose a request number between 1 and 960")
        q = fe.encoding.parse(turn_exam.questions()[args.index - 1]["prompt"])
    out = rank(q, code=args.code, top=args.top, method=args.method)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
        return
    print(WARNING)
    print("Field interpolation", args.method)
    print(f"{q.mesh}    {q.load:+d} pN nm    {q.pitch} ps/tooth    {q.support} nN limit")
    print(
        f"{out['any_credit']} of 75 with some predicted credit. {out['all_pass']} passing all four cases."
    )
    print("Code   Spacing (Å)   Axial (Å)   Tooth offset   Expected passes   Mean delivery")
    for r in out["ranked"]:
        print(
            f"{r['code']}    {r['span_angstrom']:11.2f}   {r['axial_angstrom']:9.2f}   {r['clock']:12d}              {r['estimated_passes']}/4       {r['estimated_delivery']:9.2%}"
        )
        for case, trial in r["trials"].items():
            if trial["failed"]:
                print(f"       {case:<10}  {', '.join(trial['failed'])}")
    if not out["any_credit"]:
        print("All estimates score zero. Code order breaks ties. A direct test may still pass.")
