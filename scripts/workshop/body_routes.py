"""Compare the hub connections in the H16 thinning searches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.workshop import body_routes as routes
from nanollm.workshop import body_topology as t

if __package__:
    from . import check_topology as test
else:
    import check_topology as test

PATHS = Path("reports/body-paths.json.gz")


def group(rows):
    result = {}
    for k in sorted(set(x["count"] for x in rows)):
        values = [row["fraction"] for row in rows if row["count"] == k]
        result[str(k)] = dict(
            drawings=len(values),
            minimum=min(values),
            median=float(np.median(values)),
            maximum=max(values),
        )
    return result


def overlap(a, b):
    x = set(a["removed_carbon_ids"])
    y = set(b["removed_carbon_ids"])
    return dict(
        both=len(x & y),
        left_only=len(x - y),
        right_only=len(y - x),
        intersection_over_union=len(x & y) / len(x | y),
    )


def run():
    doc = test.selection()
    paths = test.search.load_history(PATHS)
    test.search.validate(doc, paths)
    mapper = routes.Routes()
    whole = mapper.direct([])
    ref = doc["proxy"]["score_A2"]
    sets = {}
    result = {}
    choices = []
    unique = {}
    for arm in t.ARMS:
        by_run = {}
        distinct = set()
        for seed in map(str, t.SEEDS):
            choice = doc["searches"][arm][seed]["choice"]
            if choice:
                choices.append((arm + "." + seed, choice))
            rows = paths[arm][seed]
            selected = choice["path"] if choice else []
            lineage = []
            samples = []
            for r, ids in routes.accepted(rows):
                key = r["carbon_sha256"]
                if r["id"] not in selected and r["result"] != "eligible":
                    continue
                direct = mapper.direct(ids)
                fraction = r["proxy"]["score_A2"] / ref
                record = dict(count=len(direct), fraction=fraction)
                if r["result"] == "eligible":
                    samples.append(record)
                    if unique.setdefault(key, record) != record:
                        raise ValueError("Changed graph")
                    distinct.add(key)
                if r["id"] in selected:
                    lineage.append(
                        dict(
                            id=r["id"],
                            connected_centers_deg=direct,
                            pair_mDa=r["pair_mDa"],
                            **record,
                        )
                    )
            if [r["id"] for r in lineage] != selected:
                raise ValueError("Changed lineage")
            by_run[seed] = dict(eligible=group(samples), trajectory=lineage)
        result[arm] = dict(by_seed=by_run, unique=group([unique[k] for k in sorted(distinct)]))
        sets[arm] = distinct
    return dict(
        version="body-routes-v1",
        designs=test.PIN,
        paths=doc["history_sha256"],
        sources={p.name: digest(p) for p in (Path(__file__), Path(routes.__file__))},
        sectors_deg=whole,
        sites_per_section=24,
        experiments=result,
        all_eligible=group(list(unique.values())),
        common=len(sets["fixed"] & sets["updated"]),
        overlap=[
            dict(left=k, right=j, **overlap(a, b))
            for i, (k, a) in enumerate(choices)
            for j, b in choices[i + 1 :]
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", type=Path)
    op.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.record and args.record.exists():
        p.error("Choose a new report")
    d = run()
    if args.verify and t.c.encode(d) != t.c.encode(json.loads(args.verify.read_bytes())):
        raise ValueError("Different routes")
    if args.record:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(d, f, indent=2, allow_nan=False)
            f.write("\n")
    print(d["all_eligible"])


if __name__ == "__main__":
    main()
