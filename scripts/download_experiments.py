"""Restore the post-v1 AtomPile research folders and optionally check their public branches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import check_hub_v1
import download_v1 as hub

from atompile import integrity, storage
from atompile.fetch import atomic_json, digest

DEFAULT = Path("artifacts/experiments")
INDEX = hub.ROOT / "reports/experiments.json"
HUB = hub.ROOT / "reports/hub-experiments.json"


def inventory():
    options, original = hub.checked_registry(HUB, INDEX, experiments=True)
    index = json.loads(INDEX.read_bytes())
    if (
        index["format"] != integrity.EXPERIMENTS
        or index["v1_index"] != digest(hub.INDEX)
        or set(original) != set(integrity.SUPPLEMENTS) | set(integrity.HEADS)
        or len({r["archive"] for r in options.values()}) != len(options)
        or len({r["revision"] for r in options.values()}) != len(options)
    ):
        raise ValueError("Wrong experiment set or v1 parent")
    for name, r in original.items():
        adapter = name in integrity.HEADS
        if r["kind"] != ("adapter" if adapter else "dataset") or r.get(
            "experiment"
        ) != integrity.HEADS.get(name):
            raise ValueError("Inconsistent experiment kind")
    return options, original


def check(folder, ref, expected, *, api):
    """Compare the published data or weights to the checked research copy."""
    from huggingface_hub import hf_hub_download

    opts = dict(repo_id=ref["repo_id"], repo_type=ref["repo_type"], token=False)
    tip = api.repo_info(**opts, revision=ref["branch"])
    if tip.private or tip.sha != ref["revision"] or tip.id != ref["repo_id"]:
        raise ValueError("Different public branch")

    def files(rev, target):
        items = {
            p.path: p
            for p in api.list_repo_tree(**opts, recursive=True, revision=rev)
            if hasattr(p, "blob_id") and p.path != ".gitattributes"
        }
        if len(items) != target["files"] or sum(p.size for p in items.values()) != target["bytes"]:
            raise ValueError("Different number or size of files")
        return items

    def get(key, sha):
        p = Path(hf_hub_download(**opts, filename=key, revision=ref["revision"]))
        if digest(p) != sha:
            raise ValueError("Different file on the public branch")
        return p.read_bytes()

    a = files(ref["archive"], expected)
    b = files(ref["revision"], ref)
    source = json.loads((folder / "manifest.json").read_bytes())
    published = json.loads(get("manifest.json", ref["manifest"]))
    lic = check_hub_v1.compare(ref, source, published, a, b)
    pins = published["files"]
    notice = get(lic, pins[lic]["sha256"])
    model = ref["repo_type"] == "model"
    card = get("README.md", pins["README.md"]["sha256"] if model else published["readme_sha256"])
    line = b"license: apache-2.0" if model else b"license: cc-by-4.0"
    if (
        b"Work in progress" not in card
        or b"github.com/NTitterton/atompile" not in card
        or line not in card.split(b"---\n", 2)[1].splitlines()
        or (model and notice != (hub.ROOT / "third_party/Apache-2.0.txt").read_bytes())
        or (not model and b"https://creativecommons.org/licenses/by/4.0/" not in notice)
    ):
        raise ValueError("Missing research status, project or license")
    lfs = 0
    for name, row in a.items():
        p = folder / name
        if p.stat().st_size != row.size:
            raise ValueError("Changed size")
        if row.lfs is None:
            body = b"blob " + str(row.size).encode() + b"\0" + p.read_bytes()
            if hashlib.sha1(body, usedforsecurity=False).hexdigest() != row.blob_id:
                raise ValueError("Different archived blob")
        else:
            if row.lfs.sha256 != digest(p):
                raise ValueError("Different archived content")
            lfs += 1
    return dict(
        archive=ref["archive"],
        public=ref["revision"],
        files=len(a),
        bytes=expected["bytes"],
        git=len(a) - lfs,
        lfs=lfs,
        manifest=expected["sha256"],
        license_file=lic,
    )


def main():
    links, original = inventory()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", metavar="FOLDER")
    p.add_argument("--all", action="store_true", help="Fetch every registered experiment")
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument(
        "--also",
        action="append",
        type=Path,
        default=[],
        metavar="ROOT",
        help="Verify existing snapshots across --out and extra directories. Do not download missing snapshots.",
    )
    p.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    p.add_argument(
        "--check-hub",
        type=Path,
        metavar="RECEIPT",
        help="Check public branches too and write the result to a new JSON file",
    )
    args = p.parse_args()
    if args.all and args.names:
        p.error("Use folder names or --all")
    selected = list(links) if args.all else list(dict.fromkeys(args.names))
    if set(selected) - set(links):
        p.error("Unknown name. Run without arguments to list the research folders.")
    receipt = args.check_hub
    if receipt and (
        not selected
        or receipt.exists()
        or receipt.is_symlink()
        or any(receipt.resolve().is_relative_to(r.resolve()) for r in (args.out, *args.also))
    ):
        p.error("Choose at least one experiment and a fresh receipt path outside the data")
    if not selected:
        for name, r in original.items():
            print(name, r["bytes"], "bytes", links[name]["archive"])
        return

    roots = storage.folders(args.out, args.also)
    result = {}
    if receipt:
        from huggingface_hub import HfApi

        api = HfApi(token=False)
    for name in selected:
        r, record = links[name], original[name]
        print(name, record["bytes"], "bytes", flush=True)
        if args.also:
            found = integrity.verify(roots / name, sha256=record["sha256"])
        else:
            found = hub.restore(name, args.out, r, record, workers=args.workers)
        if found != record:
            raise ValueError("Archive differs from expected experiment")
        if receipt:
            result[name] = check(roots / name, r, found, api=api)
        print("verified", name, found["sha256"], flush=True)
    if args.all:
        print(integrity.verify_all(roots, index=INDEX)["bytes"], "bytes checked")
    if receipt:
        atomic_json(
            receipt, dict(registry=digest(HUB), script=digest(Path(__file__)), checks=result)
        )


if __name__ == "__main__":
    main()
