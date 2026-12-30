"""List or restore tagged 1.0 releases. By default only local registries are read."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import check_hub_v1
import download_v1 as old

from atompile.fetch import digest

VERSION = "1.0.0"
TAG = "v" + VERSION
PRIMARY = {"nanollm", "atompile"}
REPORTS = old.ROOT / "reports"
HUB = REPORTS / "hub-1.0.0.json"
DEFAULT = Path("artifacts/snapshots") / VERSION


def tag(name):
    return TAG if name in PRIMARY else TAG + "-" + name.removeprefix("nanollm-")


def original():
    core, raw = old.inventory()
    extra, info = old.checked_registry(
        REPORTS / "hub-experiments.json", REPORTS / "experiments.json", experiments=True
    )
    return {**core, "atombench": extra["atombench"]}, {**raw, "atombench": info["atombench"]}


def entry(name, reference):
    return dict(
        repo_id=reference["repo_id"],
        repo_type=reference["repo_type"],
        tag=tag(name),
        revision=reference["revision"],
        manifest=reference["manifest"],
        files=reference["files"],
        bytes=reference["bytes"],
    )


def validate(book, refs):
    if (
        set(book) != {"version", "snapshots"}
        or book["version"] != VERSION
        or set(book["snapshots"]) != set(refs)
        or len(refs) != 13
        or not PRIMARY.union({"atombench"}).issubset(refs)
    ):
        raise ValueError("Expected the 13 public release entries")
    seen = set()
    for name, r in book["snapshots"].items():
        ref = refs[name]
        base = entry(name, ref)
        if (
            set(r) != set(base)
            or any(r[k] != base[k] for k in ("repo_id", "repo_type", "tag", "files"))
            or type(r["files"]) is not int
            or not isinstance(r["revision"], str)
            or not re.fullmatch("[0-9a-f]{40}", r["revision"])
            or not isinstance(r["manifest"], str)
            or not re.fullmatch("[0-9a-f]{64}", r["manifest"])
            or r["revision"] in seen
            or type(r["bytes"]) is not int
            or r["bytes"] <= 0
        ):
            raise ValueError("Unexpected release entry for " + name)
        if name in PRIMARY:
            if (
                r["revision"] in (base["revision"], ref["archive"])
                or r["manifest"] == base["manifest"]
                or abs(r["bytes"] - base["bytes"]) > 128 * 1024
            ):
                raise ValueError("Expected revised front matter only")
        elif r != base:
            raise ValueError("This tag must identify the original public supplement or adapter")
        seen.add(r["revision"])
    return book["snapshots"]


def inventory():
    refs, raw = original()
    return validate(json.loads(HUB.read_bytes()), refs), refs, raw


def card_hash(doc):
    """Validate the front matter pin for both dataset and PEFT manifest layouts."""
    if "readme_sha256" in doc:
        return doc["readme_sha256"]
    return doc["files"]["README.md"]["sha256"]


def check_tags(items, api):
    """Check the tag namespace explicitly, even if a branch could also resolve."""
    refs = {}
    for name, r in items.items():
        key = (r["repo_id"], r["repo_type"])
        if key not in refs:
            refs[key] = api.list_repo_refs(repo_id=key[0], repo_type=key[1], token=False)
        result = refs[key]
        target = [x.target_commit for x in result.tags if x.name == r["tag"]]
        if target != [r["revision"]] or any(x.name == r["tag"] for x in result.branches):
            raise ValueError("Missing, ambiguous or moved release tag for " + name)


def remote(name, r, ref, raw, api, get, *, tagged=True):
    """Compare Git blob IDs and LFS identities without redownloading all shards."""
    opts = dict(repo_id=r["repo_id"], repo_type=r["repo_type"], token=False)
    tip = api.repo_info(**opts, revision=r["tag"] if tagged else r["revision"])
    if tip.private or tip.id != r["repo_id"] or tip.sha != r["revision"]:
        raise ValueError("Wrong public revision for " + name)

    def read(key, h, *, revision=r["revision"]):
        path = Path(get(**opts, filename=key, revision=revision))
        if digest(path) != h:
            raise ValueError("Changed public " + key)
        return path.read_bytes()

    def files(rev, record):
        found = {
            x.path: x
            for x in api.list_repo_tree(**opts, revision=rev, recursive=True)
            if hasattr(x, "blob_id") and x.path != ".gitattributes"
        }
        if len(found) != record["files"] or sum(x.size for x in found.values()) != record["bytes"]:
            raise ValueError("Different public file count or size")
        return found

    old_doc = json.loads(read("manifest.json", raw["sha256"], revision=ref["archive"]))
    doc = json.loads(read("manifest.json", r["manifest"]))
    first = files(ref["archive"], raw)
    public = files(r["revision"], r)
    license_file = check_hub_v1.compare(ref, old_doc, doc, first, public)
    content = doc["files"]
    model = r["repo_type"] == "model"
    card_pin = card_hash(doc)
    card = read("README.md", card_pin)
    if model and len(card) != content["README.md"]["bytes"]:
        raise ValueError("Different model card size")
    if (
        not card.startswith(b"---\n")
        or (b"license: apache-2.0" if model else b"license: cc-by-4.0")
        not in card.split(b"---\n", 2)[1].splitlines()
        or b"github.com/NTitterton/atompile" not in card
    ):
        raise ValueError("Missing card credit or license")
    read(license_file, content[license_file]["sha256"])
    if name in PRIMARY:
        earlier = json.loads(read("manifest.json", ref["manifest"], revision=ref["revision"]))
        if (
            content[license_file] != earlier["files"][license_file]
            or card_pin == card_hash(earlier)
            or VERSION.encode() not in card
            or (old.ROOT / "cards" / (name + "-1.0.md")).read_bytes().strip() not in card
        ):
            raise ValueError("The release needs the same license and a new versioned card")
    lfs = 0
    for path, item in public.items():
        if path == "manifest.json":
            pin = r["manifest"]
        elif path == "README.md":
            pin = card_pin
        else:
            pin = content[path]["sha256"]
            if content[path]["bytes"] != item.size:
                raise ValueError("Different size for " + path)
        if item.lfs is not None:
            if item.lfs.sha256 != pin:
                raise ValueError("Wrong Hub object for " + path)
            lfs += 1
    return dict(
        revision=r["revision"],
        manifest=r["manifest"],
        files=len(public),
        lfs=lfs,
        card=card_pin,
        license=content[license_file]["sha256"],
    )


def download(name, r, out, workers):
    """Use the same resumable, verified transfer as the original archive."""
    result = old.restore(
        name,
        out,
        {**r, "archive": r["revision"]},
        dict(sha256=r["manifest"], files=r["files"], bytes=r["bytes"]),
        workers=workers,
    )
    if (result["files"], result["bytes"]) != (r["files"], r["bytes"]):
        raise ValueError("Unexpected release inventory")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--check-hub",
        action="store_true",
        help="Check tags, metadata and payload identities anonymously",
    )
    group.add_argument("--get", action="store_true", help="Download and verify the named snapshots")
    p.add_argument("names", nargs="*", metavar="EDITION")
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    args = p.parse_args()
    items, refs, raw = inventory()
    if args.get and not args.names:
        p.error("Name at least one edition to download")
    if set(args.names) - set(items):
        p.error("Choose an edition listed without arguments")
    if args.check_hub:
        from huggingface_hub import HfApi, hf_hub_download

        client = HfApi(token=False)
        check_tags({k: items[k] for k in args.names} if args.names else items, client)
    for name in dict.fromkeys(args.names or sorted(items)):
        item = items[name]
        if args.get:
            saved = download(name, item, args.out, args.workers)
            print(name, saved["files"], "verified files at", args.out / name)
        elif args.check_hub:
            result = remote(name, item, refs[name], raw[name], client, hf_hub_download)
            print(name, result["files"], "files at", result["revision"], flush=True)
        else:
            print(name, item["bytes"], "bytes", item["repo_id"], item["tag"], item["revision"])


if __name__ == "__main__":
    main()
