# Can we make the same gear pair 10% lighter?

[Changing the teeth alone](shape-budget.md) leaves little room to reduce mass. We kept the S8 driver and the **same H16 teeth** as [Shims](shims.md), then searched for openings through the material between the H16 shaft and its rim. The two searches both found designs below 90% of the **Shims pair’s** mass. That reference already has a cut follower. It weighs less than the two intact drawings.

[![Original H16 center disk, symmetric cutouts and three pairs of different cutouts. Orange atoms mark the newly capped surfaces.](../examples/assembly/body.png)](../examples/assembly/body.html)

[Inspect the three bodies](../examples/assembly/body.html) offline. Choose **Body detail** to isolate the material within 3.3 nm of the axis. The original drawing has six spaces between the central disk and outer ring. The new openings extend those spaces toward the shaft. Orange marks the new hydrogens and their carbon neighbors. The atom centers round to the nearest 0.002 Å for display only.

| H16 body | Finished pair, Da | Saving | Follower atoms | Removed C | Added H | Graph conductance | Independent edge paths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shims reference | 136,335.168 | 0% | 11,274 | 0 | 0 | 3.888 | 48 |
| Regular openings | 122,569.712 | 10.10% | 10,018 | 1,136 | 312 | 3.457 | 48 |
| Varied openings | 122,686.300 | 10.01% | 10,090 | 1,132 | 340 | 3.425 | 48 |

The regular design retained slightly more connectivity at a slightly lower mass. The varied one moved its center of mass laterally by 0.0056 Å against 0.0443 Å for the regular one. A single search can miss good shapes. Neither measure establishes that a gear works. The numbers in the table are from a [geometry search](../reports/body-search.json) using no language model or motion labels.

## What evolved?

Start with Tom Moore’s [S8 and H16 drawings](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) and apply [tooth mask 963](two-drives.md#how-much-can-the-teeth-change) to H16. Propose straight openings parallel to the shaft in the annulus from 12 to 30 Å. Only remove carbon centers strictly inside this region. Leave every atom at radii up to 10 Å and from 32 Å out untouched, including the original hydrogen sites.

The [cutting code](../src/nanollm/workshop/body_cuts.py) converts each opening to a set of carbon sites. Remove retained carbons with fewer than two carbon neighbors where permitted. At the protected edge restore their neighbors instead. Restore any deleted site toward which two new caps would converge. Repeat until stable. Reject cycles or a failure to settle within 64 passes. This gives faceted openings even for a circular proposal.

Delete attached hydrogens and cap each exposed carbon bond with one hydrogen at 1.095 Å in the original direction. Recheck the degree of every site, connectedness, nearest carbons and cap clearances. Reject a lateral shift in the center of mass above 0.05 Å. Count all new hydrogens in the budget.

### Why use a graph score?

Place a value of one on carbon sites within 10 Å of the axis and zero at or beyond 40 Å. Give each intermediate carbon the average value of its carbon neighbors. Sum the differences along bonds leaving the inner region. This is the effective conductance of a network with unit weight on each C–C edge. It favors many short paths. The score ignores bond angles, directions, strain and the actual force law.

A separate check counts paths from the shaft to the rim that share no edge. Every finalist has 48, including the original. They can share atoms, and counting them alone cannot distinguish the three bodies. No electrical property of diamond is being estimated.

### How fair is the comparison?

We explored simple circles on the public drawing to locate the editable region. The shared starting grid then tried 512 proposals with six through nine circular openings, 16 orientations and eight radii. Of these, 93 passed the geometry and mass checks. The best had six openings and scored 3.166 on the graph.

Starting with this population, each search made 512 more proposals. At every step pick a parent uniformly from the best twelve eligible distinct cuts. Keep the higher conductance, breaking ties by lower pair mass then earlier proposal. Both use seed 240317. The random choices can differ once their search paths diverge.

- **Varied openings** can change position, distance from the shaft, both ellipse semiaxes and tilt. For even counts apply the same change to the opposite opening. The selected drawing has three different pairs. There were 311 new eligible shapes.
- **Regular openings** keep the same circles equally spaced. Change the common distance, radius and orientation. The selected drawing has six equal circular guides. There were 206 new eligible shapes.

We added the matched regular search after seeing the graph score of the varied design and before either mechanical check. Both start with the same 93 shapes. Their proposal budgets match. A larger family of shapes gives more ways to spend that budget, with no guarantee that the best design found will improve.

## Two mechanical checks

We fixed these three geometries before running either comparison. Use all three even if their ordering changes. These are exploratory practice examples for the [future benchmark](../project-design.md#what-belongs-in-the-benchmark). Keep them separate from any new held-out model scores.

1. **Twist the body.** In the isolated H16 follower hold sites within 10 Å of the shaft fixed. Hold the rim from 40 Å out at the drawing and then at ±0.1° and ±0.2° about z. Let the other atoms relax using the pinned LAMMPS AIREBO model with free boundaries. Compare the resisting torque difference between the two signs per radian and the corresponding energy curvature. A larger slope indicates more stiffness in this fixture. Report convergence and close contacts. It does not establish strength, service life or elastic recovery in operation.
2. **Drive the same load.** At the nominal Shims E mounting, try all eight starting teeth, both signs, at speed and from rest under both drives. Use 81.5 Å spacing, −5.75 Å axial offset, register 5, 42 ps per pitch and 925 pN nm nominal load with no installation errors. Use the [same pass checks](two-drives.md#what-counts-as-a-win) over 16 pitches at maximum steps of 5 and 1.25 fs. Compare the 64 decisions at each step for each machine. These are rigid simulations with the new moments of inertia. All edited atoms remain beyond the interaction range of the opposing rotor at this spacing. The shafts cannot flex or come loose.

### What did the lighter body cost in stiffness?

**Removing about 10% of pair mass reduced the follower’s torsional stiffness by 41% with regular openings and 55% with varied openings.** A graph score within 1% of the regular design concealed a much larger difference in how the follower carried twist. The direction of improvement depends on the brief. Extra flexibility might be useful for a part intended to deflect. We have not measured recovery after unloading. In a [follow-up search](body-response.md) we use the direction of each link to choose new shapes before running the atomistic tests.

Hold 1,866 sites at the hub and 3,106 sites at the rim. The free region has 6,302 sites on the original body, 5,046 on the regular version and 5,118 on the varied version. Each of the five angles starts from its own copy of the drawing. The calculation uses the isolated follower, no motor, no heat bath and no moving contacts. The same AIREBO field acts across every group. No springs enter the energy.

| H16 body | Stiffness from ±0.1° | Stiffness from ±0.2° | Energy check at ±0.1° | Energy check at ±0.2° |
| --- | ---: | ---: | ---: | ---: |
| Shims reference | 19,005 | 19,011 | 19,004 | 19,008 |
| Regular openings | 11,172 | 11,173 | 11,173 | 11,156 |
| Varied openings | 8,588 | 8,588 | 8,589 | 8,583 |

All values are **eV per radian squared**. For half-width $a$ in radians and external holding torque $T$, use $[T(a)-T(-a)]/(2a)$. For the energy check use $[U(a)+U(-a)-2U(0)]/a^2$. The clamps keep even the zero-angle drawing under load. Differencing both signs removes a constant torque offset. The two estimates agreed to within 0.16% at each setting. Both use the same potential. These small-angle tests measure stiffness in this fixture. They cannot tell us the maximum torque before failure.

### Why there are two twist reports

The [first run](../reports/body-twist.json) used L-BFGS with a target of 0.0005 eV/Å for the norm of the full mobile force vector. Five of 15 minimizations stopped early. None of the three machines had all five accepted endpoints. The original results retain their failure flags.

We [continued all 15](../scripts/workshop/body_settle.py) with a stricter target of 0.000025 eV/Å. Each continuation first reproduced the original result. It used a small probe along each conjugate direction to estimate the local force slope. This avoids choosing the last displacement by subtracting nearly equal total energies. The largest additional site displacement was 0.000283 Å or less.

Every [refined endpoint](../reports/body-settled.json) met the stricter target. A new solver instance at each final position reproduced the force field and energy. Every original bond stayed within its outer reactive cutoff at the recorded endpoints. Extra close pairs remained, including two to five C–C pairs, 29 C–H pairs and 22 H–H pairs per endpoint. Distance alone cannot classify new chemical bonds. Each complete calculation repeated on the same Spark with the same serial LAMMPS build.

To reproduce the saved results, use the [pinned serial build](bevel-flex.md#reproduce-the-comparison) and matching library. Set `NANOLLM_LMP` to the executable and `NANOLLM_CH` to the distribution’s `CH.airebo`. Supply `--library` if the shared library is elsewhere.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/body_twist.py --verify reports/body-twist.json
python scripts/workshop/body_settle.py --verify reports/body-settled.json
```

The first command can use `--record local.json` on a different build. The continuation checks the recorded original library and forces exactly. A different build needs a fresh baseline and its own comparison.

### What changed under load?

The two light bodies passed **more steady-motor starts** but lost one prescribed-speed start. No machine passed all eight conditions on any starting tooth. A lighter body can change which starts work even when every tooth is the same.

| H16 body | Speed, 5 fs | Speed, 1.25 fs | Torque, 5 fs | Torque, 1.25 fs | Gained / lost against reference at 1.25 fs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shims reference | 32/32 | 32/32 | 19/32 | 19/32 | — |
| Regular openings | 31/32 | 31/32 | 23/32 | 23/32 | 5 / 2 |
| Varied openings | 31/32 | 31/32 | 23/32 | 22/32 | 5 / 3 |

The rightmost column pairs all 64 starts by drive, tooth, direction and initial speed. At 1.25 fs, **all five gains** for each cut came on reverse starts under steady torque. Four began in motion. The fifth began from rest on tooth 2.

Both cut gears failed on tooth 0 from rest in reverse with prescribed speed. The closest pair of atoms across the gap reached 0.6770 and 0.6786 times the contact length scale. The limit was 0.68 and the original reached 0.7040. The opposing surfaces are unchanged. A different moment of inertia affects how the follower moves through that gap.

Only one of 192 pass decisions changed under refinement. The varied gear, running backward in motion at tooth 0 under steady torque, dropped from 91.68% to 88.87% of target speed over the second half. That crossed the 90% requirement. All 384 launches ran to the end. The [records](../reports/body-drives.json) keep each failed requirement.

### Work on the same successful starts

At 1.25 fs, restrict each comparison to starts that **all three designs passed**. Each cell gives total work at the brake, total supplied energy and their ratio. Supply counts positive motor work and any net depletion of stored mechanical energy.

| Motor | Common starts | Shims reference | Regular openings | Varied openings |
| --- | ---: | ---: | ---: | ---: |
| Prescribed speed | 31 | 1,344.01 / 1,994.44 eV · 67.39% | 1,368.15 / 2,016.39 eV · 67.85% | 1,366.26 / 2,018.23 eV · 67.70% |
| Steady torque | 16 | 537.47 / 542.31 eV · 99.11% | 533.35 / 537.99 eV · 99.14% | 534.04 / 538.32 eV · 99.20% |

With steady torque, the cuts delivered **slightly less work** on these shared passes, even though they passed more starts overall. The rigid model omits losses within a gear. The brake dissipates energy from [speed changes as well as steady motion](brake.md). Neither a high fraction nor a high total alone answers whether the assembly reliably delivers a required torque.

Both panels repeated exactly on the same Spark build, with 130,032,000 integration steps per complete run. Use `--check` to check the stored measurements and comparisons. Use `--verify` with the matching native build to repeat them. [Five Loads](five-loads.md) includes these same 384 measurements as part of the larger public exercise.

```sh
python scripts/workshop/body_drives.py --check reports/body-drives.json
python scripts/workshop/body_drives.py --verify reports/body-drives.json
```

## Reproduce the geometry

From a checkout with the base package, the following command regenerates the entire search on one CPU. Omit `--history` to skip the per-proposal export.

```sh
python scripts/workshop/body_search.py --verify reports/body-search.json --history history.json
```

The report gives the hash of the compact history file, counts of rejection reasons and the parents of improving designs. The first 512 entries are shared. Entries 512–1023 belong to the varied search and 1024–1535 to the regular one. The `circular` record gives the best shared seed, `ring` the final regular control and `selected` the final varied design. Slots list the angular position in thousandths of a degree, distance from the shaft and both semiaxes in hundredths of an Å, then tilt in degrees from the local radial direction.

```python
import json
from pathlib import Path
from nanollm.workshop.body_cuts import recover

report = json.loads(Path("reports/body-search.json").read_bytes())
for label in ("reference", "ring", "selected"):
    driver, follower = recover(report, label)
    print(label, len(follower.atoms), follower.inertia)
```

The returned parts contain coordinates in Å, atomic numbers and zero-based bonds. Keep the [source license](../third_party/Diamond_Machine_Parts.LICENSE) with any export. The original CAD and the [earlier tooth inventory](shape-budget.md) remain unchanged.
