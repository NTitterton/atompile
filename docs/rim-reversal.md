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
