# Can I make my own pattern?

**Gear Rims** connects two AtomPile practice studies. [Small Rim](small-rim.md) compares repeated tooth cuts under size and elastic requirements. [Mixed Teeth](mixed-teeth.md) assigns shapes to individual teeth at fixed mass. This page describes the archive in preparation. The drawings and the integer torque library are already available from this checkout.

The two studies share one physical control. `963.240317-refresh-296` in the size study and `mask963` in the mixed study have exactly the same atoms and bonds. The mixed study adds an extra half-turn of starting pairs. Take care with the **128 shared starts** when joining the motion tables. Neither repeated launches nor alternate labels for a drawing supply independent test examples.

## Try a pattern from the checkout

The program is a 16-character string with one digit for each original H16 tooth. Leading zeros matter. [Each digit](mixed-teeth.md#what-is-allowed-to-change) specifies a set of carbon removals to make before editing the interior. A pattern with excessive center-of-mass displacement is rejected at construction.

```python
from nanollm.workshop import rim_drawings as archive
from atompile import gear_rims as rims

stock, edits = archive.stock()
designs = archive.layouts()
lab = rims.Rims(stock.to_pylist(), edits.to_pylist(),
                [v for table in designs.values() for v in table.to_pylist()])
costs = rims.local_costs(archive.contact_table().to_pylist())

for name in ("0" * 16, "3010100233132320", "0123" * 4):
    gear = lab.pattern(name)
    print(name, gear.pair_mDa / 1000, rims.rms(costs, name))
    driver, follower = gear.positions(turn=2.25)
    print(len(driver), len(follower), gear.mesh.follower.bonds.shape)
```

Use the [original CAD table](shape-budget.md#check-the-numbers) to run the checkout example. The estimate is the RMS static input torque error on the 256-angle search grid in pN nm. These are precisely the errors from which the submitted patterns were chosen. A new pattern has **no** trajectory or force test until someone actually simulates it. The initial place of a gear at zero lag may be out of equilibrium.

## What identifies a site?

Keep three different indices separate.

| Field | Which frame does it use? |
| --- | --- |
| `edits.removed_carbons`, `layouts.interior` | Original intact H16 carbon IDs. Apply the tooth instructions first, then translate interior IDs into the new order. |
| `parts.origin_sites` | A triple per finished atom. An original site has `[i, -1, -1]`. An added hydrogen has `[-1, kept, removed]` for the two original carbon IDs of the cut bond. |
| `parts.bond_index` and local state arrays | Zero-based indices of the finished follower. A seated pair lists the driver first, then all follower sites. Add the driver atom count to both ends of follower bonds when forming the pair. |

The [builder](../src/nanollm/workshop/rim_drawings.py) reconstructed all 60 distinct followers on the Spark. It checked every atomic number, position and bond against the submitted design, traced each cap back to a cut edge and recovered all five pattern optima. The [reader](../src/atompile/gear_rims.py) rebuilds a follower from tables without a CAD checkout, a model or compiled simulators.

## From the released tables

Once the edition is available, reading just the geometry and cost tables will suffice for generating new programs. The optional `parts` table stores all 60 finished drawings for direct inspection.

```python
from atompile import gear_rims as rims

def inspect(root, manifest):
    db = rims.evidence(root, sha256=manifest)
    lab = rims.Rims.read(db)
    table = rims.search_table(db)
    winner = lab.pattern("3010100233132320")
    print(rims.rms(table, winner.name), winner.total_shift_A)
    print(winner.source[:2], winner.source[-2:])
    return winner
```

The drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Preserve the [original license](../third_party/Diamond_Machine_Parts.LICENSE) when distributing them.

## What is a distinct start?

One start fixes the drawing, shaft spacing, initial tooth pair, motor, direction, initial speed and integration step. The two steps are repeats at different resolutions. Pair them before counting accepted starts. The size study includes 256 launches of the original reference and ring from [earlier work](body-cuts.md). The `reused` field marks those. The `shared` field separately marks the same 128 starts in both studies. Keep only one of the two copies of each shared launch if pooling.

In the mixed study, `opening` advances through the full sixteen pitches of the follower. The driver returns to the same angle at openings 0 and 8 but the follower presents a different tooth. The size study uses all eight driver positions at one mounting register. Its teeth repeat, though its interior cuts need not. Both tables distinguish requests that never seated, completed launches that violated a physical condition, and passing launches exceeding the 80 eV supply limit.

The [motion reader](../src/atompile/rim_results.py) checks these labels, signed nominal loads, the rotor positions and step counts in each request, the energy budget and every physical value against the complete recorded result. The stationary reader reconstructs the two signs of torque individually and counts a failed search for equilibrium as a miss. The intermediate 32-angle estimate consists of the even-indexed 64-angle poses. There are no independent 32-angle trials.
