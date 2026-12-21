"""MLX-only language frontend. Run offline after caching the pinned base model."""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nanollm.prompts import ATOM_SYSTEM, BRIEF_SYSTEM, decode_request  # noqa: E402

BASE = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
REVISION = "31b70e2e869a7173562077fd711b654946d38674"


def infer(adapter, rows):
    from huggingface_hub import snapshot_download
    from mlx_lm import load
    from mlx_lm.generate import batch_generate

    path = snapshot_download(BASE, revision=REVISION, local_files_only=True)
    model, tok = load(path, adapter_path=None if adapter is None else str(adapter))
    prompts = [
        tok.apply_chat_template(row["messages"][:2], add_generation_prompt=True, return_dict=False)
        for row in rows
    ]
    generated = batch_generate(
        model,
        tok,
        prompts,
        max_tokens=[48 if row["task"] == "brief" else 8 for row in rows],
        prefill_batch_size=4,
        completion_batch_size=12,
        verbose=False,
    )
    return [s.strip() for s in generated.texts]


def run_eval(adapter, file, dest):
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    answers = infer(adapter, rows)
    correct = Counter()
    totals = Counter()
    errors = []
    for row, pred in zip(rows, answers, strict=True):
        task = row["task"]
        totals[task] += 1
        answer = row["messages"][2]["content"]
        try:
            match = (
                pred == answer if task == "site" else decode_request(pred) == decode_request(answer)
            )
        except (ValueError, TypeError, OverflowError):
            match = False
        correct[task] += int(match)
        if not match:
            errors.append(
                {"task": task, "source": row["source"], "expected": answer, "predicted": pred}
            )
    summary = {k: {"correct": correct[k], "total": total} for k, total in totals.items()}
    report = {
        "base": BASE,
        "revision": REVISION,
        "adapted": adapter is not None,
        "split": file.stem,
        "scores": summary,
        "errors": errors,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, default=Path("artifacts/nanollm-mlx"))
    p.add_argument("--base", action="store_true", help="Evaluate without LoRA")
    sub = p.add_subparsers(required=True, dest="action")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--file", type=Path, default=Path("artifacts/atompile/instructions/test.jsonl"))
    ev.add_argument("--out", type=Path, required=True)
    for kind in ("brief", "site"):
        req = sub.add_parser(kind)
        req.add_argument("prompt")
    args = p.parse_args()
    adapter = None if args.base else args.adapter
    if args.action == "evaluate":
        run_eval(adapter, args.file, args.out)
        return
    system = BRIEF_SYSTEM if args.action == "brief" else ATOM_SYSTEM
    row = {
        "task": args.action,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": args.prompt},
        ],
    }
    answer = infer(adapter, [row])[0]
    if args.action == "brief":
        print(json.dumps(decode_request(answer)))
    elif answer in ("H1", "C3", "C4"):
        print(answer)
    else:
        raise ValueError(f"Unrecognized site label {answer!r}")


if __name__ == "__main__":
    main()
