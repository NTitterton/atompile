# Can a reverse push restore the previous shape?

In [the recovery experiment](rim-recovery.md#which-gears-returned), every negative torque allowed the rim to recover when the gear started at its initial zero. Seventeen positive pushes ended at a different zero with lower energy. Call the two unloaded states **A** and **B**. The negative tests so far tell us what happens from A. What happens from B?

Use [all seventeen histories](../reports/rim-recovery.json), each with its own pair of reference shapes, load magnitude $T$ and sector. Twelve are from the direct relaxation and five from the two-stage path. Several histories involve the same gear. Keep each separately, even if they appear to have ended in the same shape.

## What would a reversible change look like?

A pulse applies a nominal torque, relaxes the atoms, removes the torque and relaxes again. All paths below begin at the **same saved B** for a given history. Forces act along the original tangents. Hub carbons stay fixed. Every other atom can move. Keep the [original constraints](sector-flex.md#which-shapes-and-loads), contact tests and convergence criteria. Check both the internal energy and the positions after every release.

| Trial | Pulses | Question |
| --- | --- | --- |
| Reverse and repeat | $-T,+T,-T,+T$ | Does the first release restore A? Do all four reach A, B, A, B in order? |
| Hold | No applied force | Does relaxing B again leave it in B? |
| Repeat positive | $+T$ | Does a second positive push also leave it in B? |
| Change sector | $-T$ in the opposite sector | Does the contact location matter? |
| Double the torque | −1,000 pN nm for histories that used +500 | Can a larger reverse pulse restore A? |

The [primary count](../configs/rim-reversal.json) is the number back in A at the **first negative release in the original sector**. Record that outcome even if a later load fails. Also require the four visits in order, plus the hold and repeated positive checks, for a complete two-cycle pass. The other two tests do not contribute to either count.

A return means every atom is within 0.01 Å of its reference position, with energy within 0.00001 eV. A third outcome, `other`, meets neither test. The [scorer](../src/atompile/rim_reversal.py) stops a branch after a failed force, solver or contact check. It retains any earlier successes and continues the other branches. Keep all 17 histories in the primary denominator.

For each frame, project the full displacement from A onto the vector from A to B. The `along` value is zero at A and one at B. The `off_axis` value measures the length of the residual divided by the distance between A and B in the same Cartesian coordinates. A value of one along the axis still allows substantial movement perpendicular to it. Use the maximum site displacement and energy for the verdict.

## Repeat from the two saved zeros

Keep the states from [the original recovery run](rim-recovery.md#how-to-repeat-it). Use the same serial LAMMPS build. The plan command verifies both starting arrays for every trial. Use a fresh output directory and one numerical thread per process.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
script=scripts/workshop/reverse_rim.py
set -- --initial runs/sector-flex --restarted runs/sector-restarts \
  --releases runs/rim-release --root runs/rim-reversal \
  --library "$LIBRARY" --workers 2
python "$script" plan "$@"
python "$script" measure "$@"
python "$script" repeat "$@"
python "$script" verify "$@"
python "$script" check
```

The second pass reverses the order of histories and independent trials. It keeps the time order inside each trial. Recheck the forces in the original atom order and compare the full state bytes. On a fresh checkout without results use `pack` before `verify`. Use `check` alone with published results to repeat just the scoring.

These are zero-temperature minimizations on cases selected because the first release changed shape. They cannot give switching times, memory lifetime, activation barriers or the frequency of such behavior on other gear families.

## Did a reverse pulse bring the rim back?

**No. All 17 first releases returned to B.** Every branch finished. The first negative pulse did deform the gear. In 14 histories the projection of the loaded positions onto the displacement from A to B was negative. That means the projection went past A, even though the full set of coordinates could be quite far from A. Once the torque came off, all 17 gears relaxed back to their changed shapes.

| Test | Histories | Unloaded states at A | At B | Other or unavailable |
| --- | ---: | ---: | ---: | ---: |
| Four alternating pulses | 17 | 0 | 68 | 0 |
| Hold without a pulse | 17 | 0 | 17 | 0 |
| Repeat positive | 17 | 0 | 17 | 0 |
| Reverse on opposite sector | 17 | 0 | 17 | 0 |
| Double the reverse torque | 5 | 0 | 5 | 0 |

All twelve direct and five restarted histories kept B during both controls. None alternated. The largest departure from B across all 124 unloaded measurements was below 0.00000327 Å for any atom and below 0.000000006 eV in energy. The acceptance tolerances were 0.01 Å and 0.00001 eV.

In sector 6 of `direct.fixed.240319.0488.C.6.1000` the first negative pulse reached a projection of −2.056, but also moved perpendicular to that axis by 2.129 times the separation of A and B. One hydrogen remained 0.2035 Å from its initial position at A. A one-dimensional position sensor would miss that discrepancy.

The [records](../reports/rim-reversal.json.gz) include 107 loaded states and 124 unloaded states, covering 2,315,576 atomic positions. A repeat on the Spark recovered all saved states. Recomputing the forces in the original atom order changed any component by less than 1.5 × 10⁻¹⁴ eV/Å. See the [branch decisions](../reports/rim-reversal.json) or [follow the motion atom by atom](rim-histories.md#follow-one-push).

These six drawings retained the change under the tested sequence. Establishing a reversible switch would require a demonstrated way to reset it. [Paths between the two shapes](shape-change.md#did-bending-lower-the-peak) give useful geometric information, but reaching a sampled point on such a path takes a constraint beyond the applied torque.
