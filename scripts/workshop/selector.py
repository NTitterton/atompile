"""Fit, lock and measure GPT-OSS choices under both drives."""

from __future__ import annotations

import argparse
from pathlib import Path

from nanollm.rival import evaluation
from nanollm.workshop import drive_metrics as metrics
from nanollm.workshop import drive_selection as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit", "requests", "predict", "commit", "measure"))
    p.add_argument("--root", type=Path, default=data.ROOT)
    p.add_argument("--checkpoints", type=Path, default=Path(".local/checkpoints"))
    p.add_argument("--archive", type=Path, help="Use an AtomPile Two Drives directory.")
    p.add_argument("--manifest", help="Expected SHA-256 of the dataset manifest.")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument(
        "--guard-service", action="store_true", help="Pause GPU work during local vLLM requests."
    )
    p.add_argument("--selection", help="Published two-drive hardware selection SHA-256.")
    p.add_argument("--choices", help="Published selector commitment SHA-256.")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Check recorded files without training or new inference.",
    )
    a = p.parse_args()
    if bool(a.selection) != (a.stage in ("requests", "predict", "commit", "measure")) or bool(
        a.choices
    ) != (a.stage == "measure"):
        p.error(
            "Use the hardware selection for all deployment work and both commitments for measurement."
        )
    if a.archive and a.stage not in ("prepare", "measure") or a.manifest and not a.archive:
        p.error("Use --archive for prepare or measure. --manifest checks that archive.")
    if a.guard_service and (a.verify or a.stage not in ("fit", "predict")):
        p.error("Use the service guard with a GPU run.")
    if not 1 <= a.reserve_gb <= 100000:
        p.error("Choose a positive disk reserve.")
    if a.stage == "prepare":
        training = data.from_archive(a.archive, a.manifest) if a.archive else data.from_receipts()
        data.materialize(a.root, training, verify=a.verify)
        return
    if a.stage == "requests":
        menus, plan = data.deployment(a.selection)
        data.materialize(a.root, menus, deployment=plan, verify=a.verify)
        return
    if a.stage in ("fit", "predict"):
        from nanollm.posttrain.text import Encoding
        from nanollm.workshop import drive_fit

        if a.stage == "predict":
            menus, plan = data.deployment(a.selection)
            data.materialize(a.root, menus, deployment=plan, verify=True)
        if not a.verify:
            drive_fit.run(
                a.root, a.stage, a.checkpoints, guard=a.guard_service, reserve=a.reserve_gb
            )
        meta = drive_fit.verify_run(a.root, a.stage)
        codec = Encoding("gpt-oss", a.checkpoints)
        menus, _ = data.restore(a.root, a.stage)
        if meta["tokens"] != drive_fit.tokenize(menus, codec).counts:
            raise ValueError("Different inputs after retokenization")
        if a.stage == "fit":
            info = metrics.fit_report(a.root)
            evaluation.publish(data.TRAIN, info, verify_only=a.verify)
            print(info["training"])
        else:
            print(meta["tokens"])
        return
    if a.stage == "commit":
        info = metrics.commit(a.root, a.selection)
        evaluation.publish(data.SEAL, info, verify_only=a.verify)
        print(info["choices"])
        return
    info = metrics.evaluate(a.selection, a.choices, source=a.archive, sha256=a.manifest)
    evaluation.publish(data.REPORT, info, verify_only=a.verify)
    print(info["panels"]["test"]["league_minus"]["supervised"])


if __name__ == "__main__":
    main()
