"""Replay a complete science curriculum from the snapshot's underlying physical tables."""

import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa

from atompile import question, tasks
from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot


def measure(data):
    """Use source-object groups for the joins while retaining the order of each split."""
    reader = question.Reader(data)
    seen = set()
    sources = defaultdict(Counter)
    counts = {}
    addressed = set()
    aligned = Counter()
    for split in tasks.SPLITS:
        if split not in data.counts[reader.tasks]:
            continue
        verified = Counter()
        answers = hashlib.sha256()
        largest = 0.0
        frames = signals = 0
        for path, _, _ in data.shards(reader.tasks, split):
            with data._open(path) as shard:
                if not shard.schema_arrow.equals(tasks.SCHEMA):
                    raise ValueError("Unexpected question schema")
                for block in shard.iter_batches(batch_size=25000, use_threads=False):
                    examples = map(tasks.Example.read, block.to_pylist())
                    for _, items in itertools.groupby(examples, key=lambda q: (q.source, q.object)):
                        requests = list(items)
                        results = reader.resolve(requests)
                        for q in requests:
                            if (
                                q.split != split
                                or q.split != tasks.split_for(q.group)
                                or bytes.fromhex(q.id) in seen
                            ):
                                raise ValueError(f"Split or repeat error in {path}: {q.id}")
                            try:
                                r = next(results)
                            except (ValueError, KeyError, IndexError) as exc:
                                raise ValueError(
                                    f"{path} {q.task} {q.source} row {q.source_rows} {q.id}"
                                ) from exc
                            if r.question != q:
                                raise ValueError("Unexpected replay order")
                            verified[q.task] += 1
                            addressed.add(r.lock_id)
                            seen.add(bytes.fromhex(q.id))
                            answers.update((q.id + " " + q.answer + "\n").encode())
                            largest = max(largest, r.angle_error)
                            frames += len(r.frames)
                            signals += int(r.signal is not None)
                            if r.references:
                                aligned["referenced_questions"] += 1
                                aligned["referenced_frames"] += len(r.references)
                                aligned["force_questions"] += int(q.task == "force")
                                aligned["frames_with_differences"] += sum(
                                    ref["different"] for ref in r.references
                                )
                            sources[q.source][split] += 1
                        if next(results, None) is not None:
                            raise ValueError("Unexpected replay count")
            print(split, Path(path).name, verified.total(), len(seen), flush=True)
        if verified.total() != data.counts[reader.tasks][split]:
            raise ValueError("Incomplete replay")
        counts[split] = dict(
            questions=verified.total(),
            tasks=dict(sorted(verified.items())),
            frame_references=frames,
            auxiliary_measurements=signals,
            max_angle_difference_deg=largest,
            ordered_answers_sha256=answers.hexdigest(),
        )
    return dict(
        snapshot=data.sha256,
        config=reader.tasks,
        questions=len(seen),
        input_objects=len(addressed),
        sources=dict(sorted(sources.items())),
        splits=counts,
        ani2x=aligned,
    )


def compare(actual, expected):
    """Compare the ordered prompts and labels across independent numerical builds."""

    def signature(record):
        parts = {}
        for name, split in record["splits"].items():
            if not 0 <= split["max_angle_difference_deg"] <= 2e-6:
                raise ValueError(f"Outside the angle replay tolerance on {name}")
            parts[name] = {k: v for k, v in split.items() if k != "max_angle_difference_deg"}
        return {**record, "snapshot": None, "splits": parts}

    if signature(actual) != signature(expected):
        raise ValueError("Ordered questions, answers or coverage differ from the reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--compare",
        type=Path,
        help="Check question IDs, labels and counts against a prior replay report",
    )
    args = parser.parse_args()
    data = Snapshot(args.snapshot, sha256=args.sha256)
    if args.report.resolve().is_relative_to(data.root):
        parser.error("Keep the report outside the snapshot")
    if args.compare and args.compare.resolve() == args.report.resolve():
        parser.error("Keep the reference and new report separate")
    pa.set_cpu_count(1)
    stats = measure(data)
    if args.compare:
        compare(stats, json.loads(args.compare.read_bytes()))
        print("Verified the same ordered questions, answers and coverage")
    atomic_json(args.report, stats)
    print(stats["questions"], "unique questions from", len(stats["sources"]), "sources")
