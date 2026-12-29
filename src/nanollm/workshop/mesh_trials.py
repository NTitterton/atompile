"""Independent signed-load experiments from the fixed full-pair equilibrium scan."""

from __future__ import annotations

import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

from atompile.fetch import digest

from . import loaded_pair as pair

d, scan = pair.d, pair.scan
encode = d.c.encode
SPEC = Path("configs/loaded-mesh.json")
PIN = "d976678757db5f8cd77002b846b2019ce512297ba4b960d3e312e49c8096b794"
PLAN = Path("reports/mesh-plan.json")
ROOT = Path("runs/loaded-mesh")
REPORT = Path("reports/mesh-contact.json")
RAW = Path("reports/mesh-contact.json.gz")
PROOF = Path("reports/mesh-audit.json")
RESULTS = Path("reports/loaded-mesh.json")
STAGES = ("record", "repeat", "audit", "recheck")
LIMIT = 24_000_000
DRAWINGS = (pair.UNIFORM, pair.INDEXED)


@lru_cache(maxsize=1)
def settings():
    if digest(SPEC) != PIN:
        raise ValueError("Different flexibility comparison")
    cfg = d.read(SPEC)
    if (
        cfg["control"] != digest(pair.PILOT)
        or cfg["patterns"] != scan.PICK
        or tuple(cfg["entrants"]) != DRAWINGS
        or cfg["load_pN_nm"] != scan.t.torque(1)
        or cfg["starts"] != 16 * 16
        or cfg["signs"] != [1, -1]
        or cfg["angle_limit_rad"] != pair.solve.MAX_ROTATION
        or cfg["force_target_eV_A"] != pair.solve.TARGET
        or cfg["torque_target_pN_nm"] != pair.solve.MAX_MOMENT
    ):
        raise ValueError("Wrong calibration or conditions")
    return cfg


def identity(index, sign, drawing):
    if (
        type(index) is not int
        or index not in range(256)
        or type(sign) is not int
        or sign not in (1, -1)
        or drawing not in DRAWINGS
    ):
        raise ValueError("Invalid loaded pair")
    return f"{index:03d}-{'p' if sign == 1 else 'm'}-{DRAWINGS.index(drawing)}"


def requests(signals):
    for i in range(256):
        for j, sign in enumerate((1, -1)):
            for name in DRAWINGS:
                data = signals[name]["64"][4 * i][j]
                scan.checked(data)
                yield dict(
                    key=identity(i, sign, name),
                    index=i,
                    sign=sign,
                    drawing=name,
                    turn=i / 16,
                    rigid=dict(zip(scan.FIELDS, data, strict=True)),
                )


def plan(scan_pin):
    cfg = settings()
    if digest(scan.REPORT) != scan_pin:
        raise ValueError("Different direct-contact scan")
    chosen = scan.p.restore(scan.PICK)
    if tuple(chosen["motion"][f"period-{k}"] for k in (1, 16)) != DRAWINGS:
        raise ValueError("Unexpected submissions")
    scan.verify(chosen, scan.REPORT, scan.RAW)
    with gzip.open(scan.RAW, "rb") as source:
        signals = json.loads(source.read(38_000_000))
    names = {}
    for name in DRAWINGS:
        mesh = pair.gears(name)
        fields = chosen["drawings"][name]["drawing"]
        if (
            fields["mass_mDa"] != scan.m.MASS
            or fields["driver"] != d.f.signature(mesh.driver)
            or fields["follower"] != d.f.signature(mesh.follower)
        ):
            raise ValueError("Different geometry or mass")
        names[name] = dict(
            driver=fields["driver"],
            follower=fields["follower"],
            driver_atoms=len(mesh.driver.atoms),
            follower_atoms=len(mesh.follower.atoms),
            pair_mDa=fields["mass_mDa"],
        )
    return dict(
        version="loaded-mesh-plan-v1",
        spec=PIN,
        scanner=scan_pin,
        records=digest(scan.RAW),
        submissions=cfg["patterns"],
        calibration=cfg["control"],
        drawings=names,
        cases=list(requests(signals)),
    )


def approved(path, value):
    if path.is_symlink() or digest(path) != value:
        raise ValueError("Need a locked plan")
    doc = d.read(path)
    cfg = settings()
    if (
        len(doc["cases"]) != 1024
        or doc["spec"] != PIN
        or doc["submissions"] != cfg["patterns"]
        or doc["scanner"] != digest(scan.REPORT)
        or doc["records"] != digest(scan.RAW)
    ):
        raise ValueError("Wrong lineup")
    for i, case in enumerate(doc["cases"]):
        expected = identity(i // 4, 1 if i % 4 < 2 else -1, DRAWINGS[i % 2])
        if (
            case["key"] != expected
            or identity(case["index"], case["sign"], case["drawing"]) != expected
            or case["turn"] != case["index"] / 16
        ):
            raise ValueError("Wrong sequence")
    return doc


def context(pin, library):
    doc = approved(PLAN, pin)
    src = pair.header(library)
    if src != d.read(pair.PILOT)["source"]:
        raise ValueError("The measured setup differs from calibration")
    return doc, dict(plan=pin, setup=src, runner=digest(Path(__file__)))


def validate(request, record, blob):
    for k in ("drawing", "turn", "sign", "rigid"):
        if record[k] != request[k]:
            raise ValueError("Different launch from the registered request")
    if record["load_pN_nm"] != request["sign"] * 925:
        raise ValueError("Wrong external moment")
    if record["stop"] is None:
        if (
            not isinstance(blob, bytes)
            or not blob
            or hashlib.sha256(blob).hexdigest() != record["state"]
        ):
            raise ValueError("Missing or altered coordinates")
    elif (
        record["stop"] not in (*pair.FAILURES, "no rigid seat")
        or blob is not None
        or record["state"] is not None
    ):
        raise ValueError("Unexpected partial state")
    if (record["stop"] == "no rigid seat") != (request["rigid"]["reason"] is not None):
        raise ValueError("Wrong initial condition")


def read_checked(path, limit):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > limit:
        raise ValueError("Missing or invalid file")
    return path.read_bytes()


def read_case(root, case):
    path = root / case["key"]
    doc = json.loads(read_checked(path / "row.json", 24_000))
    blob = read_checked(path / "state.bin", 1_000_000) if doc["state"] is not None else None
    validate(case, doc, blob)
    return doc, blob


def execute(args):
    root, stage, case, library, reserve = args
    path = root / case["key"]
    repeat = stage in ("repeat", "recheck")
    if path.is_symlink():
        raise ValueError("Unexpected trial link")
    if stage == "record":
        path.mkdir(exist_ok=True)
    elif not path.is_dir():
        raise ValueError("Missing prior trial")
    d.f.budget(path, reserve, 1_500_000)
    sim = pair.Simulator.local()
    if stage in ("record", "repeat"):
        if repeat or not (path / "row.json").exists():
            result, raw = pair.measure(
                sim, library, case["drawing"], case["turn"], case["sign"], case["rigid"]
            )
            validate(case, result, raw)
            if raw is not None:
                scan.write_once(path / "state.bin", raw, repeat)
            scan.write_once(path / "row.json", encode(result), repeat)
            if repeat:
                scan.write_once(
                    path / "repeat.json",
                    encode(dict(row=digest(path / "row.json"), state=result["state"])),
                    False,
                )
        read_case(root, case)
    else:
        row, raw = read_case(root, case)
        scan.write_once(
            path / "repeat.json",
            encode(dict(row=digest(path / "row.json"), state=row["state"])),
            True,
        )
        result = pair.audit(sim, library, row, raw)
        scan.write_once(path / "audit.json", encode(result), repeat)
        if repeat:
            scan.write_once(
                path / "confirmed.json", encode(dict(audit=digest(path / "audit.json"))), False
            )
    return case["key"]


def run(args):
    doc, stamp = context(args.plan, args.library)
    if not 0 <= args.start < args.end <= 256 or args.root.is_symlink() or args.stage not in STAGES:
        raise ValueError("Invalid range or location")
    if args.stage == "record":
        args.root.mkdir(exist_ok=True, parents=True)
    d.f.budget(args.root, args.reserve_gb, 1_100_000_000 if args.stage == "record" else 12_000_000)
    scan.write_once(args.root / "setup.json", encode(stamp), args.stage != "record")
    work = [
        (args.root, args.stage, c, args.library, args.reserve_gb)
        for c in doc["cases"]
        if args.start <= c["index"] < args.end
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for i, (task, done) in enumerate(zip(work, pool.map(execute, work), strict=True), 1):
            if task[2]["key"] != done:
                raise ValueError("Wrong task order")
            if i % 4 == 0:
                print(args.stage, i, "of", len(work), "finished", done, flush=True)


def final(root, case, n):
    folder = root / case["key"]
    if folder.is_symlink():
        raise ValueError("Unexpected folder")
    row, raw = read_case(root, case)
    proof = json.loads(read_checked(folder / "audit.json", 8000))
    expected = {"row.json", "audit.json", "confirmed.json", "repeat.json"}
    if raw is not None:
        expected.add("state.bin")
        if proof["sites"] != n or len(raw) != n * 48:
            raise ValueError("Wrong pair size")
    if proof["stop"] != row["stop"] or {q.name for q in folder.iterdir()} != expected:
        raise ValueError("Incomplete repetition or audit")
    scan.write_once(
        folder / "repeat.json",
        encode(dict(row=digest(folder / "row.json"), state=row["state"])),
        True,
    )
    scan.write_once(
        folder / "confirmed.json", encode(dict(audit=digest(folder / "audit.json"))), True
    )
    return dict(key=case["key"], record=row, check=proof)


def complete(root, doc, stamp):
    if root.is_symlink() or {q.name for q in root.iterdir()} != (
        {"setup.json"} | {c["key"] for c in doc["cases"]}
    ):
        raise ValueError("Unexpected inventory")
    scan.write_once(root / "setup.json", encode(stamp), True)
    items = []
    for case in doc["cases"]:
        sizes = doc["drawings"][case["drawing"]]
        n = sizes["driver_atoms"] + sizes["follower_atoms"]
        items.append(final(root, case, n))
    return items


def checked(items, doc):
    count = 0
    hashes = []
    sites = 0
    for case, entry in zip(doc["cases"], items, strict=True):
        row = entry["record"]
        probe = entry["check"]
        if (
            entry["key"] != case["key"]
            or probe["stop"] != row["stop"]
            or any(row[k] != case[k] for k in ("drawing", "sign", "turn", "rigid"))
            or row["load_pN_nm"] != case["sign"] * 925
        ):
            raise ValueError("Changed experiment")
        if row["stop"] is None:
            info = doc["drawings"][row["drawing"]]
            if (
                probe["sites"] != info["driver_atoms"] + info["follower_atoms"]
                or len(row["state"]) != 64
            ):
                raise ValueError("Mismatched endpoint")
            sites += probe["sites"]
            count += 1
            hashes.append([case["key"], row["state"]])
        elif row["state"] is not None or row["stop"] not in (*pair.FAILURES, "no rigid seat"):
            raise ValueError("Bad terminal status")
    return dict(
        requests=len(items),
        states=count,
        atom_records=sites,
        states_sha256=hashlib.sha256(encode(hashes)).hexdigest(),
    )


def read(path):
    if path.is_symlink() or path.stat().st_size >= LIMIT:
        raise ValueError("Unsafe results file")
    with gzip.open(path) as source:
        raw = source.read(LIMIT)
    if len(raw) >= LIMIT:
        raise ValueError("Large measurement archive")
    items = json.loads(raw)
    if encode(items) != raw:
        raise ValueError("Changed archive format")
    return items


def archive(args):
    doc = approved(PLAN, args.plan)
    if args.stage == "check":
        stamp = dict(
            plan=args.plan, setup=d.read(pair.PILOT)["source"], runner=digest(Path(__file__))
        )
        items = read(args.records)
    else:
        _, stamp = context(args.plan, args.library)
        items = complete(args.root, doc, stamp)
    summary = checked(items, doc)
    payload = encode(items)
    if len(payload) >= LIMIT:
        raise ValueError("Need a smaller result file")
    if args.stage == "pack":
        if any(p.exists() or p.is_symlink() for p in (args.out, args.records)):
            raise ValueError("Choose unused output paths")
        d.f.budget(args.records.parent, args.output_reserve_gb, LIMIT)
        scan.write_once(args.records, gzip.compress(payload, mtime=0), False)
    receipt = dict(
        version="mesh-contact-v1",
        inputs=stamp,
        **summary,
        payload=hashlib.sha256(payload).hexdigest(),
        archive=digest(args.records),
    )
    scan.write_once(args.out, encode(receipt), args.stage != "pack")
    if read(args.records) != items:
        raise ValueError("Lost launch information")
    print(summary["requests"], "recorded", digest(args.out))
    return receipt, items
