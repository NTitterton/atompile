"""Select the same training prompts and disjoint chemistry questions for both candidates."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from atompile.curriculum import examples, write
from atompile.fetch import atomic_json, digest
from atompile.tasks import seed
from nanollm.posttrain.text import MODELS, Encoding

QUOTAS = {
    "train": {
        "force": 3600,
        "species": 2800,
        "angle": 1800,
        "shell": 1500,
        "density": 1600,
        "energy": 900,
    },
    "validation": {
        "force": 300,
        "species": 300,
        "angle": 225,
        "shell": 225,
        "density": 225,
        "energy": 175,
    },
}


def choose(rows, num, key):
    buckets = defaultdict(list)
    for ex in rows:
        buckets[(ex.source, ex.answer)].append(ex)

    def order(ex):
        return seed(key + ex.id)

    ranked = []
    for values in buckets.values():
        values.sort(key=order)
        # A square-root allocation balances rare source/label pairs without letting
        # single-observation strata cover most of the training set.
        for i, item in enumerate(values):
            ranked.append(((i + 0.5) / len(values) ** 0.5, order(item), item))
    ranked.sort(key=lambda x: x[:2])
    return [t[-1] for t in ranked[:num]]


def freeze(inputs, dest):
    encoders = {name: Encoding(name) for name in MODELS}
    seen = {}
    exclude = set()
    groups = {}
    for split in QUOTAS:
        for folder in inputs:
            for ex in examples(sorted((folder / split).glob("*.parquet"))):
                if ex.split != split or groups.setdefault(ex.group, ex.split) != split:
                    raise ValueError("Chemistry group leaked between splits")
                other = seen.setdefault(ex.id, ex)
                if (ex.group, ex.answer, ex.actions) != (other.group, other.answer, other.actions):
                    exclude.add(ex.id)
    summary = {"seed": "trial-v1", "conflicts": len(exclude)}
    for split, counts in QUOTAS.items():
        selected = []
        for task, n in counts.items():
            pool = [
                v
                for k, v in seen.items()
                if v.task == task and v.split == split and k not in exclude
            ]
            # Long comparisons are retained in AtomPile but excluded from the matched batch.
            if task == "energy":
                pool = [v for v in pool if len(v.prompt) < 730]
            selected.extend(choose(pool, n, "trial-v1"))
        selected.sort(key=lambda ex: seed("trial-order" + ex.id))
        target = dest / (split + ".parquet")
        write(selected, target)
        sizes = {}
        for name, codec in encoders.items():
            counts = [len(codec.prompt(ex.prompt)) for ex in selected]
            sizes[name] = {"total": sum(counts), "maximum": max(counts)}
            for action in {a for ex in selected for a in ex.actions}:
                codec.single(action)
        summary[split] = {
            "rows": len(selected),
            "tasks": Counter(v.task for v in selected),
            "tokens": sizes,
            "sources": Counter(v.source for v in selected),
            "groups": len({ex.group for ex in selected}),
            "sha256": digest(target),
        }
        print(split, len(selected), summary[split]["tasks"], sizes, flush=True)
    atomic_json(dest / "manifest.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--dest", type=Path, default=Path(".local/trial/science"))
    args = p.parse_args()
    freeze(args.inputs, args.dest)
