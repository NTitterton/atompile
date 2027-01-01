"""Compare input bytes with public editions. Work offline unless --check-hub is set."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import httpx

from atompile import distribution
from atompile.fetch import digest

if __package__:
    from . import download_v1
else:
    import download_v1

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
POINTERS = {
    "v1": ("hub-v1", "hub-verification", "snapshots"),
    "experiments": ("hub-experiments", "hub-research-check", "experiments"),
    "1.0.0": ("hub-1.0.0", "hub-1.0.0-audit", None),
}
REPOS = {"dataset": "datasets/nicktitterton/atompile", "model": "models/nicktitterton/nanollm"}


def inputs():
    selection = json.loads((ROOT / "sources/v1.json").read_bytes())
    audit = json.loads((REPORTS / "atompile.json").read_bytes())
    totals = audit["totals"]
    if (
        selection["bytes"] != totals["verified_bytes"]
        or selection["objects"] != totals["full_objects"]
        or totals["examined"]
        != totals["frames"] + totals["sampled_out"] + totals["invalid_geometry"]
    ):
        raise ValueError("Different input selection or sampling counts")
    return dict(
        sources=audit["verified_sources"],
        objects=selection["objects"],
        bytes=selection["bytes"],
        examined=totals["examined"],
        retained=totals["frames"],
        sampled_out=totals["sampled_out"],
        invalid=totals["invalid_geometry"],
    )


def register(name):
    book, review, archive = POINTERS[name]
    registry = REPORTS / (book + ".json")
    audit = json.loads((REPORTS / (review + ".json")).read_bytes())
    proofs = audit["checks"]
    if audit["registry"] != digest(registry):
        raise ValueError("Changed registry " + book)
    if archive:
        refs, dirs = download_v1.checked_registry(
            registry, REPORTS / (archive + ".json"), experiments=name == "experiments"
        )
    else:
        refs = distribution.inventory()
        if digest(distribution.INDEX) != digest(registry) or not audit["tagged"]:
            raise ValueError("Different tagged snapshots")
    if set(proofs) != set(refs):
        raise ValueError("Different edition names")
    out = []
    for k, public in refs.items():
        proof = proofs[k]
        if archive:
            source = dirs[k]
            same = (
                proof["archive"] == public["archive"]
                and proof["public"] == public["revision"]
                and proof["manifest"] == source["sha256"]
                and proof["bytes"] == source["bytes"]
                and proof["files"] == source["files"]
            )
        else:
            same = all(proof[key] == public[key] for key in ("files", "revision", "manifest"))
        if not same:
            raise ValueError(f"Different publication record for {k}")
        out.append(
            dict(
                collection=name,
                edition=k,
                kind=public["repo_type"],
                reference="branch" if archive else "tag",
                ref=public["branch"] if archive else public["tag"],
                revision=public["revision"],
                files=public["files"],
                bytes=public["bytes"],
                manifest=public["manifest"],
            )
        )
    return out


def check_refs(rows, fetch):
    """Two anonymous metadata requests. Other branches can exist in either repo."""
    count = 0
    for kind, repo in REPOS.items():
        listing = fetch("https://huggingface.co/api/" + repo + "/refs")
        found = {}
        for ref, group in (("branch", "branches"), ("tag", "tags")):
            for record in listing[group]:
                key = (ref, record["name"])
                if key in found:
                    raise ValueError("Duplicate public reference")
                found[key] = record["targetCommit"]
        for row in rows:
            if row["kind"] == kind:
                key = (row["reference"], row["ref"])
                if found.get(key) != row["revision"]:
                    raise ValueError(f"Missing or changed {kind} {key[0]} {key[1]}")
                count += 1
    if count != len(rows):
        raise ValueError("Unknown repository")
    return count


def metadata(url):
    with httpx.stream("GET", url, timeout=20, follow_redirects=False) as response:
        response.raise_for_status()
        body = bytearray()
        for block in response.iter_bytes():
            body.extend(block)
            if len(body) > 1_000_000:
                raise ValueError("Unexpected reference list")
    return json.loads(body)


def totals(rows):
    result = {}
    for kind in REPOS:
        items = [r for r in rows if r["kind"] == kind]
        result[kind] = dict(
            editions=len(items),
            files=sum(r["files"] for r in items),
            bytes=sum(r["bytes"] for r in items),
        )
    return result


def report(live=False):
    groups = {k: register(k) for k in POINTERS}
    rows = [r for entries in groups.values() for r in entries]
    inventory = Counter((r["kind"], r["reference"], r["ref"]) for r in rows)
    if len(inventory) != len(rows):
        raise ValueError("Repeated repository reference")
    branches = groups["v1"] + groups["experiments"]
    return dict(
        inputs=inputs(),
        main_bytes=next(r["bytes"] for r in branches if r["edition"] == "atompile"),
        branches=totals(branches),
        tags=totals(groups["1.0.0"]),
        live_references=check_refs(rows, metadata) if live else None,
        editions=rows,
    )


def render(data):
    origin = data["inputs"]
    print(
        f"Raw inputs    {origin['bytes']:>18,} bytes    {origin['objects']:,} objects from {origin['sources']} sources"
    )
    print(
        f"Frames kept   {origin['retained']:>18,} of {origin['examined']:,} examined ({origin['retained'] / origin['examined']:.2%})"
    )
    print(f"AtomPile main {data['main_bytes']:>18,} bytes    included in the dataset branches")
    for group in ("branches", "tags"):
        for kind, item in data[group].items():
            label = kind + " " + group
            print(f"{label:17s} {item['bytes']:>15,} bytes    {item['editions']:>3} editions")
    print("Editions overlap. Tags repeat earlier work. Read each line separately.")
    if data["live_references"] is None:
        print("From saved audits. Use --check-hub to check current public revisions.")
    else:
        print(f"Matched {data['live_references']} public references. No payloads downloaded.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check-hub",
        action="store_true",
        help="Check branch and tag commit IDs without credentials",
    )
    cli.add_argument(
        "--json", action="store_true", help="Include sizes, manifests and commits for every edition"
    )
    args = cli.parse_args()
    data = report(args.check_hub)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        render(data)


if __name__ == "__main__":
    main()
