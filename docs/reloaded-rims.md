# Does the starting shape change the loaded response?

Two wheels cut from the same drawing can reach different shapes after contact and [release](released-rims.md). Does that difference still matter when we apply the same load again? We can measure it in the torque required to hold the input shaft, and in whether a gear meets its service limits at all.

## Give each wheel two starts

Use the six drawings at each of the same three positions, including the cases that returned within tolerance. That gives 18 comparisons and 36 attempts. For each comparison, begin with a fresh copy of the same S8 driver relaxed in isolation. The follower starts in one of two states from [Released Shapes](released-shapes.md).

* **Isolated** starts from an unloaded relaxation of the drawing.
* **Released** starts from an unloaded relaxation of the earlier loaded follower.

Rotate the two bodies to the original starting angles of that measurement. Both have the same spacing, carbon supports, applied moment of −925 pN nm and set of movable atoms. The starting angle comes from the original rigid calculation. It need not balance the torque on the relaxed shapes.

We picked this setup **after checking the starting gaps**, before reloading either state. Combining the raw driver with a relaxed follower put atoms within the reactive cutoff on some wheels. So did assembling independently relaxed bodies at the final angle reached under load. With the relaxed driver and original starting angle the minimum gap across all 36 starts was about 0.689 times the contact length, above the 0.62 limit. None had a cross-gear pair within the reactive cutoff.

## What counts as a change?

Use the [original numerical and service checks](loaded-mesh.md#read-a-score) for both arms. Count usable on both, on each alone and on neither. Keep solver problems separate from resolved service failures. For each matched success subtract the input reaction in the isolated case from the input reaction after release. The [protocol](../configs/reloaded-rims.json) counts the absolute changes above 0.30 pN nm, twice the tolerance for checking a reaction by energy differences. This threshold helps read a result. It cannot bound all sources of uncertainty.

Compare each result to the ideal input reaction of −462.5 pN nm. Keep the signed changes, since a larger reaction may reduce or increase the error. Calculate both RMS errors on exactly the same trials. Report how many remain when the stricter close-carbon screen is applied.

Each assembly starts from scratch. The same wheel contributes several observations. These comparisons describe the sensitivity of a stationary calculation on three selected poses. They cannot show what path a turning gear follows or how long a released shape persists.

## Reproduce the comparison

The [starting plan](../reports/reload-starts.json) identifies each prepared array, its two input digests and its measured opening gap. To recalculate those starts, download the two AtomPile archives and run the [checker](../scripts/workshop/reloaded_rims.py). The complete driver has 4,518 atoms and the follower adds 9,362.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/download_experiments.py held-shapes
python scripts/download_experiments.py released-shapes
tool=scripts/workshop/reloaded_rims.py
plan=11bbda8fc4d03c2431b3009490d76f8b6e92bd71eb22399c437d535c54b725bb
python "$tool" confirm --plan "$plan"
```

Use the [original LAMMPS build and potential](bevel-flex.md#reproduce-the-comparison) on a compatible host for new solves. The [solver](../src/nanollm/workshop/reloaded_rims.py) initializes only the coordinates from the two prepared states. Its hub assignments and sparse preconditioner come from the original drawing. It checks the reaction on each gear by rotating each endpoint through positive and negative angles of 0.0001 and 0.00005 radians in a fresh engine.

```sh
for stage in measure repeat verify
do
    python "$tool" "$stage" --plan "$plan" --root runs/reload-check \
        --library .local/build/force/liblammps.so || exit 1
done
python "$tool" check
```

The repeat runs through the same preparations in reverse order. A complete result includes both sets of 13,880 rows in the run directory. Each row contains three coordinates in Å followed by three force components in eV/Å, all little-endian binary64, with the driver first. The [reader](../src/atompile/reloaded_rims.py) checks each array against the recorded digest. The final `check` command uses the published measurements alone. For a fresh recording without results in the checkout use `pack` before `verify`.
