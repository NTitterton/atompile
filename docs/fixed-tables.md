# Try a repair that needs two teeth

Take the [16-tooth follower](fixed-rim.md) as a single part. The five highlighted positions can each take one of two cuts. Try one drawing across eight displacements, eight rotational registers and all signed loads. The tester gets to choose the setting where the drawing incurs the largest cost. See [all 32 drawings](../examples/assembly/five-teeth.html) offline.

## Make a two-tooth move

Get the [public fixed-rim tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-rim) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py fixed-rim
```

To reproduce the reversal and try moves with a smaller download, get four complete splits. The files total 2,127,984 bytes including shared metadata. Use `root = Path("artifacts/tables/fixed-rim")` below for this version.

```sh
atompile download fixed-rim --limit-mb 3 \
  --table sites train --table costs train \
  --table sites test --table costs test
```

The full download above also includes the angular responses and geometry used later.

```python
from pathlib import Path
from atompile import fixed_tables as f

root = Path("artifacts/experiments/fixed-rim")
db = f.evidence(root)
game = f.surface(db, "train")
print(game.worst(0))
print(game.moves(0)[0])
print(game.moves(0, 2)[0])
assert all(step["change"] > 0 for step in game.moves(0))
first = game.moves(0, 2)[0]
assert first["teeth"] == [11, 15] and first["change"] < 0
print(game.worst(first["mask"]))
```

The five bits stand for teeth **0, 11, 12, 13, 15** from least significant to most significant. A one changes cut 0 to cut 3. For example, 18 sets bits 1 and 4. Each move toggles exactly the requested number of bits, even if a tooth already has cut 3. Negative change is an improvement. This exercise allows using the measured training costs for search. Comparing all moves on the test grid would use the answers.

## Test the two fixed designs

Add `costs/test` and `sites/test`. The two endpoints of the experiment were committed before the new grid ran. Mask 31 uses all five changes. Mask 0 uses the same tooth throughout. A different design at each register is a separate task.

```python
test = f.surface(db, "test")
for choice in [0, 31]:
    print(f.word(choice), game.worst(choice), test.worst(choice))
for surface in [game, test]:
    interaction = surface.interactions()
    print(surface.part, interaction["paths"])
    for model in interaction["orders"]:
        print(model["order"], model["choice"],
              model["measured_excess"] / surface.scale)
```

Each entry of `costs` holds sums of squared integer ticks per load and counts of missed and clipped samples. Divide the sum by `surface.scale` for mean squared input torque error in (pN nm)². The two scales differ because the training grid has 256 angles and the test grid has 512. The [interaction diagnostic](fixed-rim.md#does-the-tester-simply-choose-a-different-load) uses these same sums. Only the 32 common drawings enter that calculation. Every measurement at one setting shares the same fixture and angles.

## Read the signed observations

Add just the first site shard of `panels/test`. Each row contains one drawing at one angle, with a list of signed readings. The first angle for that site is at offset `first_angle` in the split. The public reader checks every tick against the site's digest.

```python
import numpy as np

site = f.sites(db, "test")[0]
readings = f.panel(db, "test", 0)[f.word(31)]
assert readings.shape == (512, 36)
print(site["span_mA"], site["axial_mA"], site["register"])
load_index = site["loads"].index(-1144)
column = readings[:, load_index]
ok = column >= -f.c.MAX
for tick in column[~ok]:
    print(f.g.STOPS[int(tick) - f.c.MIN])
print("Evaluated angles", int(np.count_nonzero(ok)))
if ok.any():
    print("First valid signed error", column[ok][0] / 1000, "pN nm")
assert f.losses(readings, "test")["cost"] == test.costs[31, 0].tolist()
```

Within a site, drawings are sorted by their physical word. The angle `turn64` counts sixty-fourths of a tooth pitch. Training angles run from 0 through 1,020 in steps of four. Test angles run from 1 through 1,023 in steps of two. Loads increase by magnitude, positive then negative. Every numerical tick equals 0.001 pN nm. Stop codes are the seven integers starting at −2,147,483,648. A missed pose costs 6,000². Clip other errors at ±3,000 pN nm before squaring. These are stationary rigid contacts. No drive cycles or material deformation enter these costs.

## Rebuild the atoms

Add `rotors/geometry`, `edits/geometry` and both `layouts` splits. The optional `designs/geometry` table lists 49 unique drawings and their exact identities. The `selections/train` table holds the 45 outcomes from the training search. The register-specific designs only have measurements at their assigned settings unless they also occur in the 32 subsets.

```python
from atompile import gear_rims

stock = gear_rims.Rims.read(db)
gear = stock.pattern(f.word(31))
assert gear.pair_mDa == 115570736 and gear.total_shift_A < 0.05
print(gear.mesh.driver.atoms.xyz.shape, gear.mesh.follower.atoms.xyz.shape)
```

These coordinates are local to the rotors. The `span_mA` and `axial_mA` fields hold absolute placement coordinates in thousandths of an ångström. For the tester's pose, add the fitted lag to the rotational register. A stored signed error alone cannot recover that lag.

## Verify the archive

The [builder](../src/nanollm/workshop/fixed_archive.py) takes training values from [Whole Pattern](pattern-tables.md) and the new grids from [Fixed Rim](fixed-rim.md#run-the-new-grid). Each drawing and installation needs only one copy. `sites` records the flat Parquet offsets and the SHA-256 of the complete contiguous little-endian signed 32-bit array in drawing, angle, load order. The [reader](../src/atompile/fixed_tables.py) checks the data against those digests. The package audit also recovers every score from the signed data and compares all atomic positions, bonds, mass and displacement with the assembled drawings.

For a fresh build set `GRIDS` to the measured directory and `OUT` to a new output path. Create the build receipt and the audit once in a checkout without those two files. To verify an existing copy set `OUT` and `PIN` to the published directory and trusted manifest digest and run just the final command.

```sh
tool=scripts/workshop/pack_fixed.py
python "$tool" build --root "$GRIDS" --parent artifacts/experiments/whole-pattern --folder "$OUT"
PIN=$(shasum -a 256 "$OUT/manifest.json" | cut -d' ' -f1)
python "$tool" audit --folder "$OUT" --sha256 "$PIN"
python "$tool" audit --folder "$OUT" --sha256 "$PIN" --verify
```

This is a public practice set. The five changes came from optimizing against the training distribution. All 32 combinations share one body, one driver and eleven untouched teeth. Keep the whole family together for a future test of unfamiliar shapes. Reusing training values from Whole Pattern gives no additional independent conditions.
