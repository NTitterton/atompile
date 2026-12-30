# Which starts did each gear gain or lose?

The same pair of gears can pass under speed control and fail when the driver accelerates under constant torque. This collection follows [an attempt to improve that behavior](indexed-motion.md). Each H16 has the same moving mass and mounting constraints as its competitors in the search. The old `mask963`, a separate comparison, lies outside the four-cut alphabet. All gears face the same brake setting of 925 pN nm.

## Compare an opening

Get the [public tooth-launches tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-launches) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py tooth-launches
```

Start with `paired/new`. Each row already has the reference result for the same start with sixteen repeats of cut zero. The [primary drawing](../reports/motion-proposals.json) is the one chosen before the direct test.

```python
from atompile import tooth_launches as launch

db = launch.evidence("artifacts/experiments/tooth-launches")
word = "2121011122020131"
picked = [r for r in launch.paired(db) if r["word"] == word]
assert len(picked) == 128
assert sum(r["reference"] for r in picked) == 111
for row in picked:
    if row["change"]:
        print(row["opening"], row["motor"], row["start"], row["change"])
print("Net change", sum(r["change"] for r in picked))
```

An opening selects one of 16 relative tooth alignments. `tooth` identifies the input tooth, `register` its mounting code and `clock` the follower register at the start. For each opening try speed and torque control. Within each, start moving forward, moving backward, from rest forward and from rest backward. `code` runs from 0 to 127 in this order. The nominal schedule allows 42 ps per pitch for 16 pitches, with an extra half pitch for the speed ramp from rest. Under steady torque the actual travel can differ.

* `first` and `fine` use the 5 and 1.25 fs step limits, respectively. `passed` requires both. On success `lower_pN_nm` takes the lower of the two mean output torques. A failure has no accepted torque.
* `change` is +1 for a gain, −1 for a loss and zero when both outcomes match. Use `reference` to distinguish a shared failure from a shared pass. Count losses even if the improved total looks promising.
* `earlier` covers nine development patterns and the external comparison. `new` covers four selections and two further controls. Keep related patterns and the same physical starts together when splitting. This is a public practice set with all outcomes visible.

## Examine one pair of integrations

The `launches` table keeps all 4,096 direct evaluations, including zero credit, failed criteria, source work and the unrounded record. `motion_ok` is the mechanical verdict before applying the separate energy cap. `energy_limit` reports a block. A trial must satisfy the original mechanical and energy requirements to count.

```python
import json

rows = [r for r in launch.attempts(db, "new")
        if r["word"] == word and r["code"] == 127]
assert [r["panel"] for r in rows] == ["5fs", "1.25fs"]
for row in rows:
    raw = json.loads(row["result_json"])
    print(row["panel"], raw["status"], row["failed"], row["supply_eV"])
assert all(r["passed"] for r in rows) == picked[127]["passed"]
```

Read `rotors/geometry` together with `plans/settings` to recover the shared S8 driver, all 16 follower designs and the experiment controls. Positions in Å are local to each rotor. Bond indices start at zero. A drawing hash covers the atomic numbers, positions and ordered bonds. The rotor table omits the absolute assembly pose. Use the opening and [mounting rules](../configs/five-loads.json) with the [direct driver](../src/nanollm/workshop/tooth_motion.py).

```python
gears = launch.inventory(db)
assert len(gears) == 17
print(len(gears["S8"]["atomic_numbers"]), len(gears[word]["atomic_numbers"]))
```

## Audit a prediction

The `masks/search` table records the 128 estimated outcomes for each drawing and resolution actually simulated. Only 48 of 6,656 drawings reached the fourth stage. A missing stage has no prediction. Two 32-digit hexadecimal strings record passes and results with extra clearance, force and speed margins. Bit 0 represents code 0. The accompanying digest identifies the full scalar estimate. Only the nine development patterns have scalar estimates here, in `estimates/pilot`. Their five settings include a 10 fs check absent from the selection procedure.

```python
plans = launch.plans(db)
pool, roles = launch.selection(plans, launch.ledger(db))
assert word == roles["primary"]
prediction = launch.predictions(pool, [word])[word]["paired"]
assert int(prediction.sum()) == 119
print("False passes", sum(bool(prediction[r["code"]]) and not r["passed"]
                          for r in picked))
print(launch.replay(db)["primary"])
```

The last line reads all tables except `rotors`. It replays the search from saved estimates, rechecks calibration and both direct panels, and compares the result with the committed score. The reader needs no simulator. These calculations use rigid rotors, one load and a fixed sample of conditions. A reliable start on this panel provides no evidence of temperature tolerance or fatigue life.

## Rebuild the archive

Use the [packager](../scripts/workshop/pack_indexed.py) from the repository root with all measurement files available. Choose an empty destination and separate any existing receipt and audit from a fresh build. Supply the printed manifest hash for both audit commands.

```sh
python scripts/workshop/pack_indexed.py build --folder "$DEST"
python scripts/workshop/pack_indexed.py audit --folder "$DEST" --sha256 "$HASH"
python scripts/workshop/pack_indexed.py audit --folder "$DEST" --sha256 "$HASH" --verify
```

The package includes [Tom Moore's source notice](../third_party/Diamond_Machine_Parts.LICENSE). Retain it alongside the credits for the edited drawings and simulated results.
