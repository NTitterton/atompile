"""Fetch only model assets pinned in configs/models.json. No remote code."""

import argparse
import hashlib
import json
from pathlib import Path

from atompile.catalog import Source, hub_object
from atompile.fetch import Budget, client, digest, fetch, gigabytes


def retrieve(name, root, budget, weights=False):
    model = json.loads(Path("configs/models.json").read_text())[name]
    base = "https://huggingface.co/" + model["model"]
    version = model["revision"]
    target = root / name / version
    target.mkdir(exist_ok=True, parents=True)
    # Reuse the large-object HTTP and recovery code. Model assets stay out of AtomPile.
    source = Source(name, "weights", "model", model["license"], base, version, model["model"])
    with client() as http:
        for file, spec in sorted(model["files"].items(), key=lambda x: x[1]["bytes"]):
            if not weights and file.endswith(".safetensors"):
                continue
            checksum = spec["checksum"]
            size = spec["bytes"]
            dest = target / file
            dest.parent.mkdir(exist_ok=True, parents=True)
            if checksum.startswith("blob:"):
                if size > 2**20:
                    raise ValueError("Unexpected Git blob size")
                if dest.exists():
                    body = dest.read_bytes()
                else:
                    budget.check(target, size)
                    response = http.get(f"{base}/resolve/{version}/{file}")
                    response.raise_for_status()
                    if response.url.scheme != "https":
                        raise ValueError("Non HTTPS asset")
                    body = response.content
                    budget.charge(len(body))
                oid = hashlib.sha1(
                    f"blob {size}\0".encode() + body, usedforsecurity=False
                ).hexdigest()
                if len(body) != size or "blob:" + oid != checksum:
                    raise ValueError(f"Bad Git blob {file}")
                if not dest.exists():
                    tmp = dest.with_suffix(dest.suffix + ".partial")
                    tmp.write_bytes(body)
                    tmp.replace(dest)
            elif dest.exists():
                if dest.stat().st_size != size or "sha256:" + digest(dest) != checksum:
                    raise ValueError(f"Corrupted model file {file}")
            else:
                shard = hub_object(source, file, size, checksum.split(":", 1)[1])
                scratch = root / "objects"
                fetch(http, shard, scratch, budget)
                dest.hardlink_to(shard.local(scratch))
            print(name, file, size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["inkling", "gpt-oss"])
    p.add_argument("--output", type=Path, default=Path(".local/checkpoints"))
    p.add_argument("--weights", action="store_true", help="Include locked SafeTensors shards")
    p.add_argument("--max-gb", type=gigabytes, default=100_000_000)
    p.add_argument("--reserve-gb", type=gigabytes, default=40_000_000_000)
    args = p.parse_args()
    transfer = Budget(args.max_gb, args.reserve_gb)
    for model in args.models:
        retrieve(model, args.output, transfer, args.weights)
    print(f"Verified. Transferred {transfer.written:,} bytes")
