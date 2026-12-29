# What happens when one eighth of the rim carries the load?

[Restoring 26 carbons](reinforce.md#how-much-material-did-the-lightest-pass-need) produced a pair 16.50% lighter than the reference that passed two cycles when its entire rim had to move together. Meshing gears can load a much smaller region. Release that rim and push on one eighth of the follower at a time. Which regions move by the intended amount? Which come back?

## Keep the mounting and load sites identical

The [matched drawings](../reports/rim-arcs-plan.json) share the same 1,587 fixed carbon sites on the hub and exactly the same atoms and unit forces at the eight load locations. A sector spans two pitches. Its force is spread over 190–250 carbon sites at radii of at least 4 nm, between two fixed directions 45° apart in the original drawing. The carbon sites within 1 nm of the axis remain fixed. Every other atom can move, including all hydrogens.

| Drawing | Atoms in the follower | Pair mass, Da | Earlier result under whole-rim twist |
| --- | ---: | ---: | --- |
| Parent before reinforcement | 9,134 | 113,514.414 | Bent too far |
| Reinforced | 9,170 | 113,836.780 | Passed both cycles |
| [Previous lightest pass](lighter-gears.md#how-light-was-the-best-passing-pair) | 9,298 | 115,154.128 | Passed both cycles |

The mass includes the S8 driver. The calculation contains only the H16 follower. Start each of the four loads at each sector from the same relaxed shape for that drawing. Apply a constant tangential force field corresponding to +500, −500, +1,000 or −1,000 pN nm on the original drawing. Record the actual torque on the relaxed coordinates. Remove the load and relax the structure again, starting from that particular loaded state. With three initial states, 96 loaded states and 96 returns, there can be 195 states per pass.

## What constitutes a local pass?

The [prespecified rule](../configs/rim-arcs.json) requires both signs at 1,000 pN nm to pass at an arc. All eight arcs must pass for a whole drawing. Keep the results at half load for checking how much the response departs from a linear spring.

1. Check the forces, contacts, bonds and convergence at the initial zero, the loaded state and its return. Include numerical stops in the denominator.
2. Project the displacement from the initial zero onto the [unit force field](sector-flex.md#what-is-stiffness-when-the-rim-can-bend). Require a displacement in the applied direction equivalent to 20–40 millidegrees. This measure agrees with the angle for small rigid rotations. A bending rim can also translate or distort, so a pass answers a different physical question from the original test.
3. On return to zero, require every atom to lie within 0.01 Å of its initial relaxed position and the internal energy within 0.00001 eV of the starting value. Use the [free-rim return test](rim-recovery.md), preserving every site identity and allowing no realignment.

Use the original serial AIREBO solver at zero temperature. Compare signed responses and the change in secant stiffness on matched sectors. These isolated, static loads differ from a moving contact between two flexible gears.

## Repeat on a compatible build

Use the [reference drawings and engine](sector-flex.md#reproduce-the-drawing-list). Set `LIBRARY` to the serial LAMMPS shared library and `STATES` to a fresh directory for this comparison. The second pass uses a separate directory and reverses the order of gears, sectors and loads. Both passes recompute the internal energy, forces and residuals at the stored coordinates in finished atom order.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/workshop/rim_arcs.py plan --verify
plan=6a10b332b89b7733660ef20a1a4ed2119a4a2ba3a681c85be5177706e6cc59dc
for step in record verify
do
  python scripts/workshop/rim_arcs.py run --plan "$plan" --root "$STATES" \
    --library "$LIBRARY" --"$step"
done
python scripts/workshop/rim_arcs.py run --plan "$plan" --check
```

Use the first two runs with fresh output paths. The final command checks the archived measurements and scores without evaluating forces again.

## What changed when we released the rim?

**All three gears recovered every time. All three bent too far in every sector.** The five added chains improved stiffness at all eight locations compared with the parent. The reinforced follower still deflected at least 118 millidegrees where the brief asked for at most 40. Its 39.61–39.69 millidegree [whole-rim result](reinforce.md#how-much-material-did-the-lightest-pass-need) depends on how it is held and loaded.

Each range covers 16 signed tests at 1,000 pN nm nominal magnitude, with each arc tested in both directions. The sign of the applied load sets the positive direction for the displacement. The actual moment changes slightly as the atoms move relative to the shaft.

| Follower | Equivalent local deflection, mdeg | Actual moment magnitude, pN nm | Sectors in range | Sectors that returned |
| --- | ---: | ---: | ---: | ---: |
| Parent | 122.37–180.21 | 967.06–1,005.39 | 0/8 | 8/8 |
| Reinforced | 118.02–165.23 | 967.31–1,004.98 | 0/8 | 8/8 |
| Previous lightest pass | 109.13–157.33 | 966.96–1,005.32 | 0/8 | 8/8 |

Use both signs to estimate stiffness from the difference in force and displacement. At 1,000 pN nm the reinforced version gained 2.04–9.09% against the parent and lost 4.77–14.62% against the heavier previous pass. Across all 24 gear and sector combinations, the largest relative change in stiffness on doubling the nominal torque from 500 to 1,000 was under 0.15%. The extra bending is already visible at the smaller load.

Every one of the 96 signed loads reached a resolved state. On unloading, the largest residual displacement of any site was 0.00000108 Å, and the largest absolute energy difference from the corresponding unloaded start was below 0.0000000041 eV. Those small differences describe numerical recovery to the starting minimum. They say nothing about fatigue. The two Spark passes agreed on [all 195 states](../reports/rim-arcs.json.gz) and [all decisions](../reports/rim-arcs.json).

The change of fixture releases the outer ring, allows the hub hydrogens to move, and concentrates the force in one sector. It also changes how we measure deflection. This comparison alone cannot assign the increase to one of those changes. A design brief needs to specify **where the force acts** as carefully as its magnitude.
