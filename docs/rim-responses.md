# After the force comes off

**Rim Responses** pairs a gear's original relaxed geometry with the loaded geometry and the one reached after removing the load. It also records how a reinforcement search changed the carbon network. Follow an individual atom without aligning frames or assigning a new identity to a hydrogen.

[Find the lightest reinforcement](reinforce.md) · [Measure return to zero](rim-recovery.md) · [Check all eight arcs](rim-arcs.md) · [Understand the two fixtures](elastic-gears.md#compare-two-kinds-of-torque)

**[Download Rim Responses](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-responses)** as a public AtomPile practice release. The [audit](../reports/rim-responses-audit.json) checked 1,316 states and 12,846,445 atom records, including 512 releases. These include previously published measurements. The 606 repair proposals use a different table from the final force evaluations.

```sh
# Full snapshot, including source records and credits
python scripts/download_experiments.py rim-responses
```

## Choose the right branch

| Split | Drawings | Starting state for a measurement | Question |
| --- | ---: | --- | --- |
| `reinforce` | 18 | Previous frame of two consecutive whole-rim cycles | How little material can we add to bring deflection into the required band? |
| `travel` | 11 | Repeat from the original drawing with three times the search range | Did the angular search limit prevent reaching equilibrium? |
| `direct` | 42 | Direct relaxation, then each local force from that same zero | Does the rim come back after the localized force is removed? |
| `restarted` | 12 | A different path to the initial minimum | Does the reference state affect recovery? |
| `arcs` | 3 | A distinct zero per gear, with eight sectors in each | Can the reinforced design meet a local displacement target in every sector? |

For a local trial the key `2.-1000.off` means the **release** following a nominal −1,000 pN nm load in sector 2. Its applied load is zero. Compare its atom positions against `zero` to measure recovery. The stored step displacement instead describes the change from `2.-1000`, the position just before release. The next signed loading begins at `zero` again. Look up `start` to avoid interpreting all the rows as one trajectory.

In a whole-rim trial each new row does begin at its predecessor. The applied moment is a generalized torque. The external site forces used in the local fixture have no direct equivalent here.

## Read one release

To load just the first completed direct measurement, use the [reader installation](data.md#install-just-the-reader) and a new folder. The first call requests 1.68 MB including all the direct scalar data. The second adds the atomic states for one drawing, about 7.83 MB. Add ASE to construct the final atom objects.

```python
from pathlib import Path
from atompile import rim_responses as gear, tables

root = Path("runs/response-example")
name = "rim-responses"
directory = root / name
sha = "4484e7d4b6ca0cf3ebbe507b624c02497935391a7d28d6b75c487048b0aa32b7"
tables.obtain(name, out=root,
              tables=[("rotors", "geometry"), ("trials", "direct"),
                      ("readings", "direct")])
db = gear.evidence(directory, sha256=sha)
trial = next(t for t in gear.trials(db, "direct") if t["saved"] == 17)
tables.obtain(name, out=root, tables=[("states", "direct")],
              offset=trial["offset"], take=trial["saved"])
```

Use a matching manifest and checkout with the [snapshot reader](../src/atompile/rim_responses.py). Use `rotors/geometry` and the matching `trials`, `readings` and `states` split. An entry in `trials` gives the offset and number of rows in both other tables. States are sharded by drawing so a selective read can stop after one complete test.

```python
import numpy as np
from atompile import rim_responses as gear

def one_release(directory, sha256):
    db = gear.evidence(directory, sha256=sha256)
    trial = next(t for t in gear.trials(db, "direct") if t["saved"] == 17)
    reference, held, released = next(gear.releases(db, trial))
    delta = released.data[:, :3] - reference.data[:, :3]
    distance = np.linalg.norm(delta, axis=1)
    site = int(distance.argmax())
    print(trial["id"], held.record["step"], site, distance[site])
    print(released.diagnostics["change_eV"])
    return [point.ase() for point in (reference, held, released)]

frames = one_release(directory, sha)
```

`releases` yields complete triples. For scoring, inspect **every** trial and use `grade` with the full scalar record and `rules/settings`. Keep source failures and local stops in the denominator. Use `points` to read all available frames, including a load whose unloading failed. The central return criterion requires a maximum shift of at most 0.01 Å and a change of at most 0.00001 eV in internal energy, plus the convergence and contact checks.

ASE reports the bare internal energy in eV and forces in eV/Å. The array `external_eV_A` stores the separate external site loads for a free rim. The `hub` and `rim` arrays indicate support and load sites. Atom indices refer to the finished follower. An ID in the list `body_carbons` instead identifies a deleted carbon on the common reference. Compare related designs using their [original site identities](elastic-gears.md#follow-a-carbon-site).

### Do different pushes reach the same shape?

For a larger example use the full snapshot. The three large shifts of [one gear](rim-recovery.md#one-large-shift) have nearly identical final configurations. Compared to the first new zero, the maximum separation of any site was under 0.00000061 Å after either of the other pushes. Both differed substantially from the initial zero. These are three transitions from the same shape, not three steps in sequence.

```python
db = gear.evidence(Path("artifacts/experiments/rim-responses"), sha256=sha)
drawing = next(t for t in gear.trials(db, "direct")
               if t["id"] == "fixed.240317.0420.D")
runs = {q[1].record["step"]: q for q in gear.releases(db, drawing)}
before, held, after = runs["0.1000"]
y = after.data[:, :3]
print((np.linalg.norm(y - before.data[:, :3], axis=1) > 0.1).sum())  # 4189
for step in ("4.500", "4.1000"):
    print(np.linalg.norm(y - runs[step][2].data[:, :3], axis=1).max())
```

[Compare the two poses](../examples/assembly/return.png) or [choose another load](../examples/assembly/return.html). To measure the share of movement on the far side, use the sector labels of the original design. Measure displacement relative to the first relaxed zero.

```python
x = before.rotor["positions_angstrom"]
sector = np.floor(np.arctan2(x[:, 1], x[:, 0]) / (np.pi / 4)).astype(int) % 8
d = y - before.data[:, :3]
w = np.sum(d * d, axis=1)
print(w[sector == 4].sum() / w.sum())     # 0.711...
print(np.square(d[:, 2]).sum() / w.sum())  # 0.00837...
```

With the full snapshot and project dependencies, run `python scripts/workshop/return_view.py --verify` to compare all eight pose pairs with the offline drawing. Use `--out` and a fresh path to create another copy. The drawing stores rounded coordinates. The distance bins, maxima and counts use unrounded states.

Use the same full snapshot to predict responses to [several simultaneous pushes](shared-load.md). The public table calculation reproduced every projected response and all chosen allocations on the Spark.

```python
import json
from atompile import shared_load

predicted = shared_load.from_tables(db)
plan = json.loads(Path("reports/shared-load-plan.json").read_text())
assert predicted == plan["drawings"]
```

## Recover the repair search

For each of two original designs the search tries immediate additions or starts by exchanging carbon chains at constant mass. For each attempted move the archive retains the affected sites, predicted bound, mass change, trial spring score or solver error and resulting carbon identity. A step lists the size of the larger proposal pool and the reasons alternatives were omitted before scoring. A missing child score never participates in the maximum.

```python
from atompile import rim_edits

def lightest(db):
    result = rim_edits.scores(db)
    key = result["lightest"]
    return key, result["drawings"][key]["pair_mDa"] / 1000
```

This check uses only the search tables, `rules` and the `reinforce` trial and reading metadata. It recovers all 40 nomination slots from 606 scored attempts in 56 menus. The same candidate may qualify under several mass limits. The [search reader](../src/atompile/rim_edits.py) redoes the arithmetic and selection. Recomputing spring estimates or AIREBO forces from scratch requires the [original experiment](reinforce.md).

## Keep related measurements together

The initial zero and eight signed states of each of the 52 complete earlier trials also appear in [Elastic Gears](elastic-gears.md). The two direct trials that stopped before completion have no release rows here. Their original partial records stay in that earlier archive. The restarts begin at the completed second minimum. The intervening graph relaxation is also available in that archive.

When fitting a model, avoid placing related searches, starting frames, neighboring releases or a wider numerical repeat on different sides of a train/test split. Use the carbon digest, the trial's origin and the state digests together. Equal state digests identify exact repetitions. Differing digests are compatible with the same drawing. All results concern simulated quasi-static loading on an isolated gear. They leave thermal lifetime, irreversible damage and moving contact open.
