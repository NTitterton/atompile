"""Find published tables and bound a transfer offline. Payloads remain on the Hub."""

from __future__ import annotations

import json
import re

from . import resources

INDEX = resources.SNAPSHOTS.with_name("table-guide.json")
FORMAT = "atompile-table-guide-v1"


def validate(book):
    if book["format"] != FORMAT or not book["editions"] or not book["schemas"]:
        raise ValueError("Unknown or empty table guide")

    def name(s):
        return isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9]\w*(?:[-.]\w+)*", s, re.ASCII)

    def positive(n):
        return type(n) is int and n > 0

    for schema in book["schemas"]:
        if (
            not schema
            or len({k for k, _ in schema}) != len(schema)
            or any(not name(k) or not isinstance(t, str) or not t for k, t in schema)
        ):
            raise ValueError("Expected unique named fields and types")
    for key, r in book["editions"].items():
        if (
            not name(key)
            or not name(r["branch"])
            or not r["tables"]
            or any(not re.fullmatch("[0-9a-f]{40}", r[k]) for k in ("revision", "archive"))
            or not re.fullmatch("[0-9a-f]{64}", r["manifest"])
            or not re.fullmatch("[0-9a-f]{64}", r.get("public_manifest", ""))
            or r["manifest"] == r["public_manifest"]
            or r["revision"] == r["archive"]
            or any(not positive(r[k]) for k in ("manifest_bytes", "other_bytes", "other_files"))
        ):
            raise ValueError("Invalid release or byte counts")
        seen = set()
        for t in r["tables"]:
            pair = t["config"], t["split"]
            if (
                pair in seen
                or not all(map(name, pair))
                or type(t["schema"]) is not int
                or not 0 <= t["schema"] < len(book["schemas"])
                or not t["parts"]
                or any(not positive(n) or not positive(b) for n, b in t["parts"])
            ):
                raise ValueError("Invalid table partition in " + key)
            seen.add(pair)
    return book


def read(path=INDEX):
    return validate(json.loads(path.read_bytes()))


def entries(book, words=(), *, edition=None, config=None, split=None, fields=()):
    terms = [term.casefold() for word in words for term in word.split()]
    for k, info in book["editions"].items():
        if edition and edition != k:
            continue
        for t in info["tables"]:
            if config and config != t["config"] or split and split != t["split"]:
                continue
            columns = book["schemas"][t["schema"]]
            names = [column for column, _ in columns]
            text = " ".join([k, t["config"], t["split"], *names]).casefold()
            if any(word not in text for word in terms) or not set(fields).issubset(names):
                continue
            yield k, t


def sizes(parts, offset, take):
    """Row ranges pay for complete intersecting shards, even at the boundary."""
    if (
        type(offset) is not int
        or offset < 0
        or take is not None
        and (type(take) is not int or take < 1)
    ):
        raise ValueError("Use a nonnegative offset and positive row count")
    start = 0
    matched = stored = nbytes = count = 0
    for rows, size in parts:
        stop = start + rows
        overlap = (stop if take is None else min(stop, offset + take)) - max(start, offset)
        if overlap > 0:
            count += 1
            nbytes += size
            matched += overlap
            stored += rows
        start = stop
    if not count:
        raise ValueError(f"Offset {offset} outside split of {start} rows")
    return dict(selected_rows=matched, stored_rows=stored, parquet_bytes=nbytes, shards=count)


def describe(book, edition, table, *, offset=0, take=1):
    info = book["editions"][edition]
    s = sizes(table["parts"], offset, take)
    data = s["parquet_bytes"] + info["other_bytes"]
    total = data + info["manifest_bytes"]
    name = table["config"]
    split = table["split"]
    limit = (data + 999999) // 1000000
    base = f"atompile download {edition} --table {name} {split}"
    if offset:
        base += f" --offset {offset}"
    if take is not None:
        base += f" --take {take}"
    base += f" --limit-mb {limit}"
    view = f"atompile inspect artifacts/tables/{edition} {name} {split} --sha256 {info['manifest']}"
    # The first shard may be absent when reading from the middle of a split.
    view += (
        " --schema" if offset == 0 else f" --files --offset {offset} --take {s['selected_rows']}"
    )
    return dict(
        edition=edition,
        config=name,
        split=split,
        branch=info["branch"],
        revision=info["revision"],
        url="https://huggingface.co/datasets/nicktitterton/atompile/tree/"
        + info["revision"]
        + "/data/"
        + name
        + "/"
        + split,
        manifest=info["manifest"],
        columns=book["schemas"][table["schema"]],
        rows=sum(n for n, _ in table["parts"]),
        table_bytes=sum(b for _, b in table["parts"]),
        selection=dict(
            offset=offset, **s, bytes=total, files=s["shards"] + info["other_files"] + 2
        ),
        commands=[base + " --plan", base, base + " --verify", view],
    )


def configure(sub):
    p = sub.add_parser(
        "find", help="Search release tables and column names offline and estimate a download"
    )
    p.add_argument(
        "words", nargs="*", help="Match all words in edition, table, split or column names"
    )
    p.add_argument("--edition", help="Exact edition, e.g. repairs")
    p.add_argument("--config", help="Exact table name")
    p.add_argument("--split", help="Exact split name")
    p.add_argument(
        "--field", action="append", default=[], help="Require this top-level field. Repeat for more"
    )
    p.add_argument(
        "--offset", type=int, default=0, help="First row for a transfer, starting at zero"
    )
    n = p.add_mutually_exclusive_group()
    n.add_argument("--take", type=int, default=1, help="Rows to request. Default is one row")
    n.add_argument("--all-rows", action="store_true", help="Estimate all remaining rows")
    view = p.add_mutually_exclusive_group()
    view.add_argument(
        "--commands",
        action="store_true",
        help="Print checkout commands for exactly one matching split",
    )
    view.add_argument("--schema", action="store_true", help="Show every matching split's fields")
    view.add_argument(
        "--json", action="store_true", help="Show sizes, schemas and commands as JSON"
    )


def show(args):
    book = read()
    found = list(
        entries(
            book,
            args.words,
            edition=args.edition,
            config=args.config,
            split=args.split,
            fields=args.field,
        )
    )
    if args.commands and len(found) != 1:
        raise ValueError(f"{len(found)} matches. Select one with --edition, --config and --split")
    results = [
        describe(book, k, t, offset=args.offset, take=None if args.all_rows else args.take)
        for k, t in found
    ]
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    elif args.commands:
        row = results[0]
        print("#", row["url"])
        print(
            f"# {row['selection']['bytes']:,} bytes in a fresh directory, including supporting files"
        )
        print("\n".join(row["commands"]))
    else:
        print(
            f"{'Edition':20s} {'Configuration':29s} {'Split':15s} {'Rows':>13s} {'Fields':>6s} {'Download bytes':>17s}"
        )
        for r in results:
            print(
                f"{r['edition']:20s} {r['config']:29s} {r['split']:15s} {r['rows']:13,} {len(r['columns']):6d} {r['selection']['bytes']:17,}"
            )
            if args.schema:
                for k, t in r["columns"]:
                    print(f"  {k:28s}  {t}")
        print(
            f"{len(results)} matching splits. Sizes include full shards, manifests, credits and license for each separate download."
        )
