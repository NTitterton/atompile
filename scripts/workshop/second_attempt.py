"""Check whether a known mounting is a useful alternative to repeating a build."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import digest
from nanollm.rival import evaluation, league, repair
from nanollm.workshop import assess, dataset, episode_archive, reset_test
from nanollm.workshop import second_attempt as study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("select", "test", "measure", "replay"))
    cli.add_argument("--root", type=Path, default=study.ROOT)
    cli.add_argument("--reports", type=Path, default=Path("reports"))
    cli.add_argument("--controls", type=Path, default=repair.ROOT)
    cli.add_argument("--first", type=Path, default=assess.ROOT)
    cli.add_argument("--second", type=Path, default=reset_test.ROOT)
    cli.add_argument(
        "--reset-sha256", help="Use the second 96, checked against this published selection."
    )
    cli.add_argument("--sha256", help="Digest of this comparison's chosen builds")
    cli.add_argument("--repairs", type=Path, default=dataset.FOLDER)
    cli.add_argument("--repairs-sha256")
    cli.add_argument("--episodes", type=Path, default=episode_archive.FOLDER)
    cli.add_argument("--episodes-sha256")
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    cli.add_argument("--reserve-gb", type=float, default=10)
    a = cli.parse_args()
    reset = a.reset_sha256
    tag = study.label(reset)
    replay = a.phase == "replay"
    if bool(a.sha256) != (a.phase != "select") or not 1 <= a.reserve_gb < 100000:
        cli.error("Require --sha256 only after selection and a positive finite disk reserve")
    if (a.repairs_sha256 or a.episodes_sha256) and (
        not replay or not a.repairs_sha256 or bool(reset) != bool(a.episodes_sha256)
    ):
        cli.error("Use the Repairs digest in replay, plus the Episodes digest for the second 96")
    report = a.reports / f"second-attempt-{tag}.json"
    selected = a.reports / f"second-attempt-{tag}-selection.json"
    archive = a.reports / f"second-attempt-{tag}-trials.json.gz"
    live = not a.verify and a.phase in ("select", "test")
    with TemporaryDirectory() as work, ThreadPoolExecutor(max_workers=a.workers) as executor:
        pool = executor if live else None
        tmp = Path(work)
        root = a.root / tag
        if replay:
            root = tmp / "runs"
            study.restore(root, archive, a.sha256, reset)
            if a.repairs_sha256:
                from one_cut import published

                inputs = published(tmp, a.repairs, a.repairs_sha256)
                a.first = inputs["evaluation"]
                a.controls = inputs["controls"]
                if reset:
                    a.second = published(tmp, a.episodes, a.episodes_sha256, episodes=True)[
                        "evaluation"
                    ]
        learned = a.second if reset else a.first
        with league.lock(root, verify=not live):
            if a.phase == "select":
                choices = study.select(root, learned, reset, pool, a.reserve_gb)
                league.ensure(selected, choices, verify=a.verify)
                print(study.tally(choices), digest(selected))
                return
            choices = study.frozen(selected, a.sha256, root, learned, reset)
            refs = study.references(a.controls, a.first, learned, reset, tmp / "cut")
            results = study.test(root, choices, a.sha256, refs, pool, a.reserve_gb)
            if a.phase == "test":
                print(results[1:])
                return
            raw = study.evidence(root, a.sha256, reset)
            if a.verify or replay:
                if raw != league.restore(archive):
                    raise ValueError("Unexpected additional trials")
            else:
                league.store(archive, raw)
            output = study.measure(choices, a.sha256, results)
            evaluation.publish(report, output, verify_only=a.verify or replay)
            print(output["primary"])


if __name__ == "__main__":
    main()
