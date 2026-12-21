"""Check the public Hub branches against both the v1 files and the published notices."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import download_v1 as release

from atompile.fetch import atomic_json, digest


def compare(ref, old, published, a, b):
    """Retain every payload, allowing changes only in the card, manifest and new license."""
    is_model = ref["repo_type"] == "model"
    lic = "LICENSE" if is_model else "LICENSE.md"
    manifest = old["files"]
    files = dict(manifest)
    if not is_model:
        files["README.md"] = dict(sha256=old["readme_sha256"])
    if set(a) != set(files) | {"manifest.json"} or set(b) != set(a) | {lic}:
        raise ValueError("Unexpected or missing published files")
    if {k: v for k, v in old.items() if k not in ("files", "readme_sha256")} != {
        k: v for k, v in published.items() if k not in ("files", "readme_sha256")
    }:
        raise ValueError("Changed published schema or row counts")
    if set(published["files"]) != set(manifest) | {lic}:
        raise ValueError("Different file table")
    for name, row in manifest.items():
        if name == "README.md":
            continue
        if (
            row != published["files"][name]
            or a[name].blob_id != b[name].blob_id
            or a[name].size != b[name].size
        ):
            raise ValueError("Changed contents at " + name)
    return lic


def check(name, root, out, *, api):
    from huggingface_hub import hf_hub_download

    ready, inventory = release.inventory()
    ref = ready[name]
    expected = inventory[name]
    options = dict(repo_id=ref["repo_id"], repo_type=ref["repo_type"], token=False)
    tip = api.repo_info(**options, revision=ref["branch"])
    if tip.private or tip.sha != ref["revision"]:
        raise ValueError("Unexpected current branch for " + name)

    def fetch(key, revision, sha):
        path = Path(hf_hub_download(**options, filename=key, revision=revision))
        if digest(path) != sha:
            raise ValueError("Different published " + key)
        return path.read_bytes()

    def listing(revision, record):
        items = {
            p.path: p
            for p in api.list_repo_tree(**options, recursive=True, revision=revision)
            if hasattr(p, "blob_id") and p.path != ".gitattributes"
        }
        if len(items) != record["files"] or sum(q.size for q in items.values()) != record["bytes"]:
            raise ValueError("Unexpected file count or total size")
        return items

    raw = fetch("manifest.json", ref["archive"], expected["sha256"])
    current = fetch("manifest.json", ref["revision"], ref["manifest"])
    a = listing(ref["archive"], expected)
    b = listing(ref["revision"], ref)
    old = json.loads(raw)
    new = json.loads(current)
    lic = compare(ref, old, new, a, b)
    head = new["files"]["README.md"]["sha256"] if lic == "LICENSE" else new["readme_sha256"]
    card = fetch("README.md", ref["revision"], head).decode()
    if "Work in progress" not in card or "github.com/NTitterton/atompile" not in card:
        raise ValueError("Missing public status or source link")
    fetch(lic, ref["revision"], new["files"][lic]["sha256"])
    links = 0
    git = 0
    for key, p in a.items():
        if key == "manifest.json":
            continue
        pin = (
            old["readme_sha256"]
            if key == "README.md" and "readme_sha256" in old
            else old["files"][key]["sha256"]
        )
        if p.lfs is not None:
            if p.lfs.sha256 != pin:
                raise ValueError("Wrong content identifier at " + key)
            links += 1
        else:
            item = root / name / key
            body = item.read_bytes()
            identity = b"blob " + str(len(body)).encode() + b"\0" + body
            if (
                hashlib.sha1(identity, usedforsecurity=False).hexdigest() != p.blob_id
                or hashlib.sha256(body).hexdigest() != pin
            ):
                raise ValueError("Different regular Git blob at " + key)
            git += 1
    out[name] = dict(
        archive=ref["archive"],
        public=ref["revision"],
        files=expected["files"],
        bytes=expected["bytes"],
        lfs=links,
        git=git,
        manifest=expected["sha256"],
        license_file=lic,
    )
    print(name, "OK", links, "LFS", git, "Git files + manifest", flush=True)


if __name__ == "__main__":
    from huggingface_hub import HfApi

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=release.DEFAULT, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("names", nargs="*")
    args = p.parse_args()
    links, _ = release.inventory()
    result = {}
    client = HfApi(token=False)
    for name in args.names or list(links):
        if name not in links:
            p.error("Unknown or incomplete release")
        check(name, args.root, result, api=client)
    if args.out:
        if args.out.exists() or args.out.resolve().is_relative_to(args.root.resolve()):
            p.error("Choose a fresh path outside the data")
        atomic_json(
            args.out,
            dict(registry=digest(release.HUB), script=digest(Path(__file__)), checks=result),
        )
