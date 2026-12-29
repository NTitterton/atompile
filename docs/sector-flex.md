# Does pushing on one arc of the gear change which shape wins?

The [Sectors players](sectors.md) choose between ways of moving a few carbons, trained on spring calculations. When a few teeth carry the load, the spokes beneath them may matter most. The earlier [atomistic twist](body-response.md) forces the rim to rotate as a single ring. It could miss local weakness. This check lets the rim flex and every hydrogen relax.

## Which shapes and loads?

Take one evaluation parent from each of the six original searches. The [selection](../scripts/workshop/select_flex.py) chooses the smallest SHA-256 of the seed `2731801`, a single space and the menu ID, encoded in UTF-8. It uses no stiffnesses or player actions. Compare the parent with all six equal-composition edits. Use two **opposite** 45° sectors on every member of that group, pushed one at a time.

| Parent | Parents available | Sector indices | Pair mass, Da | Carbon sites in follower |
| --- | ---: | --- | ---: | ---: |
| fixed.240317.0420 | 98 | 0 and 4 | 122,103.554 | 6,606 |
| fixed.240318.0348 | 87 | 1 and 5 | 122,698.226 | 6,654 |
| fixed.240319.0488 | 53 | 2 and 6 | 121,789.252 | 6,580 |
| updated.240317.0412 | 5 | 3 and 7 | 122,404.084 | 6,628 |
| updated.240318.0134 | 75 | 0 and 4 | 122,383.924 | 6,628 |
| updated.240319.0164 | 122 | 1 and 5 | 122,203.419 | 6,617 |

All 42 [drawings](../reports/sector-flex-plan.json) are distinct. Their supports, load sites and force vectors matched exactly. All use the tooth-edited H16 from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Pair mass includes the S8 driver. Only the H16 follower is present in the force calculation.

## What is stiffness when the rim can bend?

Start from the drawing. Hold the 1,587 carbon sites within 10 Å of the axis at their original coordinates. On the rim at radii of at least 40 Å, distribute a tangential force over the carbon sites in one arc. Use the original positions to calculate the same unit-moment field $f$ as in [the spring problem](sectors.md#how-is-one-sector-measured). This gives 190 to 250 loaded sites, depending on the arc. The sector also exerts a net sideways force.

First relax at zero load. Call this geometry $y_0$. At a nominal torque $T$, start again from $y_0$. Apply constant forces in the original directions. Record the actual moment after deformation too. The dimensionless displacement is

$$
q(T)=\sum_i f_i \cdot (y_i(T)-y_{0,i}).
$$

This is a small angle in radians for a purely rotational motion about the original axis. It also measures local bending or translation. The work done by applying these forces along the displacement from the relaxed shape is $Tq(T)$. The [solver](../src/nanollm/workshop/sector_forces.py) minimizes the AIREBO energy minus this work after converting to eV. A graph-based change of coordinates helps the optimizer and contributes no energy.

For magnitudes 500 and 1,000 pN nm, [compute](../src/atompile/sector_flex.py) the slope between the two equally large opposing loads.

$$
K(T) = \frac{2T}{q(T)-q(-T)}.
$$

Compare an edit to its parent at each amplitude by $K_\text{edit}/K_\text{parent}-1$. In a purely linear response, twice the sum of changes in stored energy equals $T(q(T)-q(-T))$ and the two slopes are equal. We keep both departures from linearity. An energy mismatch may reflect nonlinear response or a transition between different relaxed shapes. Numerical convergence and structural damage get separate checks.

The two sectors can expose a bad trade. Passing both cannot establish that the other six pass. This exercise checks the spring approximation on a small, balanced panel of related bodies. It does not revise the original test score.

## Reproduce the drawing list

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/workshop/select_flex.py --verify
```

The [selection code](../src/nanollm/workshop/flex_panel.py) hashes the coordinates and normalized forces separately. It checks the composition and exact carbon indices after rebuilding every variant. The selection repeated on the Spark.
