"""Recover model inputs without using long-run outcomes. Keep the short trials separate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import full_menu as menu
import numpy as np
import portfolio
import pyarrow as pa
import turn_store as store

from atompile.atlas import referenced
from atompile.curriculum import examples
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint as prompt_id
from nanollm.gears import turn_arrays as ta
from nanollm.gears.kinetic import assess
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.moving_arena import CENTER

SOURCE = menu.panel.BASE / "scripts/placement_states.py"


def prompts(archive, role):
    split = "train" if role == "play" else role
    source = referenced(archive.root, archive.files, f"data/design/{role}/drive.parquet")
    records = list(examples([source]))
    positions = menu.partition(records, menu.settings()[0]) if role == "test" else {}
    skip = menu.settings()[0]["test"]["skip"]
    rows = []
    for r in records:
        b = menu.rt.MovingBrief(**json.loads(r.details))
        if (
            b.mesh not in menu.rt.GEARS[split]
            or r.split != split
            or r.id != prompt_id(r.prompt)
            or r.group != "mesh/" + b.mesh
            or r.object != b.mesh
            or tuple(r.actions) != ta.CODES
        ):
            raise ValueError("Different prompt")
        slot = positions.get(r.id)
        cohort = role if slot is None else ("reserved" if slot >= skip else "earlier")
        rows.append(
            dict(
                id=r.id,
                mesh=b.mesh,
                prompt=r.prompt,
                details=r.details,
                cohort=cohort,
                position=slot + 1 if slot is not None else None,
            )
        )
    stamp = menu.panel.read(store.sim.RECEIPT)["splits"][split]["roles"][role]
    if fingerprint([r["id"] for r in rows]) != stamp["order"]:
        raise ValueError("Shuffled requests")
    return rows


def inputs(a, archive, cfg, role, rows):
    import placement_states as states
    import torch

    from nanollm.posttrain import adapter
    from nanollm.posttrain.encode import ACTION_ID

    states.CACHE = a.boundaries
    if digest(states.FOLDER / "readout.safetensors") != cfg["readout"]:
        raise ValueError("Different unmodified vocabulary projection")
    ds = states.features(archive, "drive", role)
    data, cert = states.recover(ds, "drive", role, a.states, archive.sha256)
    if cert["sha256"] != cfg["inputs"][role] or [(r.id, r.prompt) for r in ds.rows] != [
        (r["id"], r["prompt"]) for r in rows
    ]:
        raise ValueError("Stale states or mismatched prompt IDs")
    head = adapter.Readout.load(states.FOLDER)
    if head.softcap != 0 or head.base.dtype != torch.bfloat16:
        raise ValueError("Expected the BF16 GPT-OSS projection")
    selected = torch.tensor([ACTION_ID[c] for c in ta.CODES])
    hidden = data["hidden"]
    scores = torch.cat([head.native(x) for x in hidden.split(2048)])
    active = scores[:, selected]
    scores[:, selected] = -torch.inf
    # The earlier partition excluded all 1,026 code tokens. Only 75 will change here.
    other = torch.logaddexp(data["other"], scores.logsumexp(-1))
    maximum = torch.maximum(data["max_other"], scores.amax(-1))
    z = torch.logaddexp(active.logsumexp(-1), other)
    direct = torch.logaddexp(data["other"], scores.index_copy(1, selected, active).logsumexp(-1))
    if not torch.allclose(z, direct, atol=1e-5, rtol=0):
        raise ValueError("Missing vocabulary mass")
    ids = [r["id"] for r in rows]
    cols = dict(
        hidden=hidden.float().numpy(),
        native=active.numpy(),
        other_log_z=other.numpy(),
        max_other=maximum.numpy(),
    )
    meta = store.save(a.out, role, "states", ta.pack("states", ids, **cols))
    return dict(
        states=meta,
        source=cert,
        tokens=head.tokens[selected].tolist(),
        state_sha256=ta.signature(cols["hidden"]),
        max_log_partition_error=float((z - direct).abs().max()),
    )


def feedback(a, role, rows, obs):
    n = len(rows)
    delivery = np.empty((n, ta.N, 36), dtype=np.float64)
    passed = np.empty(delivery.shape, dtype=np.bool_)
    league = np.empty((n, ta.N), dtype=np.float64)
    for i, row in enumerate(rows):
        b = menu.rt.MovingBrief(**json.loads(row["details"]))
        v = b.outcomes(obs[b.mesh])
        scores, ok, _ = assess(v, b.support, b.goal)
        delivery[i] = np.where(ok, v["delivery_fraction"], 0)
        passed[i] = ok
        league[i] = 0.25 * scores[:, CENTER] + 0.25 * scores.mean(axis=1) + 0.5 * scores.min(axis=1)
    t = ta.pack("short", [r["id"] for r in rows], delivery=delivery, passed=passed, league=league)
    return dict(
        short=store.save(a.out, role, "short", t),
        grades=delivery.size,
        passes=int(passed.sum()),
        placements=int(passed.all(-1).sum()),
        feasible=int(passed.all(-1).any(-1).sum()),
    )


def prepare(a):
    spec = store.settings()
    archive = Snapshot(a.machines, sha256=menu.settings()[0]["machines"])
    data = {}
    prior = set()
    for role in ta.ROLES:
        rows = prompts(archive, role)
        ids = {r["id"] for r in rows}
        if prior & ids or len(rows) != len(ids):
            raise ValueError("Overlapping roles")
        prior.update(ids)
        if a.kind == "states":
            item = inputs(a, archive, spec, role, rows)
            item["prompts"] = store.save(
                a.out, role, "prompts", pa.Table.from_pylist(rows, schema=ta.PROMPT)
            )
        else:
            obs = portfolio.observations(a, sorted({r["mesh"] for r in rows}))
            item = feedback(a, role, rows, obs)
            del obs
        data[role] = item
        print(role, item[a.kind]["bytes"], item[a.kind]["sha256"], flush=True)
    proof = dict(
        protocol=digest(store.POLICY),
        machines=archive.sha256,
        script=digest(Path(__file__)),
        arrays=digest(Path(ta.__file__)),
        roles=data,
    )
    menu.panel.source.write_once(a.out / (a.kind + ".json"), proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("states", "short"))
    p.add_argument("--machines", type=Path, default=menu.MACHINES)
    p.add_argument("--boundaries", type=Path, default=Path("runs/boundaries"))
    p.add_argument("--states", type=Path, default=Path("runs/placement-states"))
    p.add_argument("--out", type=Path, default=store.CACHE)
    args = p.parse_args()
    if any(
        args.out.resolve().is_relative_to(x.resolve())
        for x in (args.machines, args.states, args.boundaries, menu.REPORTS)
    ):
        p.error("Keep exports separate")
    pa.set_cpu_count(1)
    if args.kind == "states":
        import torch

        torch.set_num_threads(1)
    prepare(args)
