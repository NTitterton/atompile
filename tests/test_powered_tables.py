import gzip
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import assemblies, library, powered
from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.library import motor_score
from nanollm.library import powered as source
from nanollm.synthesis import questions, space


def context():
    req = space.Request(space.Window("S8-S16", 80, 0, 810, 50), 6, "delivery")
    options = [None] + [dict(edits=[j, 0], span=80, axial=0, registration=0) for j in range(1, 16)]
    domain = SimpleNamespace(
        choices=lambda p: (range(16), range(16), range(9), range(7), range(16))
    )
    return req, domain, {"S8-S16": options}


@pytest.mark.parametrize("role", library.ROLES)
def test_reuses_prompt_but_fits_only_new_rewards(tmp_path, role):
    req, domain, archive = context()
    programs = powered.physical.programs(req.window, archive)
    old_group = SimpleNamespace(
        request=[req],
        programs=np.array([programs]),
        target=[14],
        rewards=np.array([np.arange(16) / 16]),
    )
    training = SimpleNamespace(groups={"supervision": old_group}, archive=archive)
    label = (tuple(space.CENTER), 0.0) if role == "supervision" else ()
    obs = questions.Observation(role, req, dict(status="unseated"), *label)
    p = tmp_path / "prompts.parquet"
    library.write(p, library.prompts(training, role, [obs], domain), library.PROMPT)
    prior = pq.read_table(p).to_pylist()[0]
    rewards = [1.0 if j in (4, 5) else 0.0 for j in range(16)]
    actions = {prior["request_id"]: dict(powered=9, prescribed=4)}
    ((r, choices),) = powered.labels(p, role, {req: rewards}, archive, actions)
    assert r["programs"] == prior["programs"] and r["prompt"] == prior["prompt"]
    if role == "supervision":
        assert prior["target_index"] == 14 and r["target_index"] == 4
        assert r["target"] == space.program_codes(programs[4])
    else:
        assert r["target_index"] is None and r["target"] is None
    assert [x["utility"] for x in choices] == rewards
    assert choices[9]["chosen_by"] == (["powered"] if role == "test" else None)
    assert choices[4]["chosen_by"] == (["prescribed"] if role == "test" else None)


def test_motor_ledger_repricing_and_duplicate_protection():
    req, _, _ = context()
    keys = assemblies.keys("play", req)
    rewards = [0.75, 0.25] + [0.0] * 14
    payoff = float(np.float32(0.5 + 0.5 * np.tanh(1.5)))
    games = [
        dict(
            **keys,
            epoch=e,
            update=e,
            duel=d,
            rival_epoch=-1,
            proposal=0,
            rival=1,
            utility=0.75,
            rival_utility=0.25,
            payoff=payoff,
        )
        for e in range(8)
        for d in range(16)
    ]
    powered.check_games(games, {req: rewards})
    with pytest.raises(ValueError, match="Incomplete"):
        powered.check_games(games[:-1], {req: rewards})
    with pytest.raises(ValueError, match="Wrong"):
        powered.check_games([*games, games[0]], {req: rewards})
    games[2]["payoff"] = -payoff
    with pytest.raises(ValueError, match="payoff"):
        powered.check_games(games, {req: rewards})


def test_recover_compressed_trials_without_cad_or_torch(tmp_path, monkeypatch):
    role = "supervision"
    source_dir = source.ROOT / role
    if not (source_dir / "window-0001.json").exists():
        pytest.skip("Requires two small real observations")
    dest = tmp_path / role
    dest.mkdir()
    protocol = source.read(source_dir / "protocol.json")
    monkeypatch.setattr(
        source,
        "windows",
        lambda *args: [(i, space.Request.read(b["request"])) for i, b in enumerate(data)],
    )
    atomic_json(dest / "protocol.json", protocol)
    payload = [source.read(source_dir / f"window-{i:04d}.json") for i in range(2)]
    data = [r["block"] for r in payload]
    n = sum(t["steps"] for b in data for g in b["trials"] for t in g)
    record = dest / "frozen.json"
    atomic_json(
        record,
        dict(
            signature=digest(dest / "protocol.json"),
            files=[r["sha256"] for r in payload],
            steps=n,
            trials=64,
        ),
    )
    receipt = digest(record)
    info = dict(receipt=receipt, steps=n, trials=64, windows=2)
    report = dict(physical={role: info}, choice=dict(tables={role: receipt}))
    args = (
        tmp_path,
        role,
        protocol["plan"],
        protocol["cfg"],
        protocol["prior"],
        protocol["library"],
        report,
    )

    def replace_archive():
        with gzip.open(dest / "blocks.jsonl.gz", "wt") as stream:
            for b in data:
                stream.write(json.dumps(b) + "\n")

    replace_archive()
    sizes = motor_score.dimensions()
    results = [
        r
        for b in powered.read_blocks(*args)
        for r in powered.trials(b, role, protocol["plan"], sizes)
    ]
    assert len(results) == 64 and {r["challenge"] for r in results} == {0, 3}
    assert pa.Table.from_pylist(results, schema=powered.MOTION).to_pylist() == results
    assert fingerprint(data[0]) == payload[0]["sha256"]
    data[0]["trials"][1][0]["load_work_ev"] += 1
    replace_archive()
    with pytest.raises(ValueError, match="trajectory"):
        list(powered.read_blocks(*args))
