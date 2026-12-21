# A movable output shaft

What would happen if the gears could separate at a high force and recover on their own? The usual [full cycles](motion.md) clamp both axes in space. Here the follower shaft can slide along the line of centers. We specified the [sensitivity experiment](../configs/radial.json) after the two nominal examples below and before measuring the new support conditions on the panel.

## A spring and a damper

Let `x` be the outward displacement of the follower axis in Å. The spring has zero force at the installed span. We prepare the usual loaded starting orientation on locked axes and then release the radial clamp at zero radial velocity. The starting transient counts. The driver still follows a prescribed angle. On the output side the angular and radial coordinates evolve together with forces and torque computed from all interacting atoms.

- The radial equation is `m x'' = F_x − k x − c x'`. The angular equation is `I β'' = τ − b β'`. The spring and guide are ideal. The moving mass is the sum of atomic masses of the output gear. The rotational inertia uses distances from its CAD axis.
- The translational spring constant in eV/Å² is the value in N/m divided by 16.02176634. The damper coefficient is `2 ζ √(k m)` in these internal units. Angular drag matches the earlier study. Both damping terms are integrated exponentially between half drifts. The two kinetic energy decreases give separate registers for heat lost in the support and work delivered to the load.
- Track the maximum of the full input reaction and the output guide reaction. For the moving shaft the radial support force is the spring and damper sum. The transverse components still react the contact forces. Include contact, angular kinetic, radial kinetic and spring energies in the change of stored energy. Check net motor work against the stored energy change plus both dissipation registers. Divide useful load work by positive motor work plus any depletion of the initial energy.
- The integrator rebuilds the contact list when the sum of both rotational arc bounds and the change in shaft position reaches the 0.85 Å clearance of the list. Exceeding 1.5 Å travel in either direction stops the test. Slip and collision stops remain in force. Finishing a trajectory still requires the original tracking, clearance, phase, support and energy checks to count as a pass.

The [simulation](../src/nanollm/transmission/radial.py) treats each rotor as balanced about its axis. It ignores coupling to small center-of-mass offsets, which it records for inspection. The moving guide has no independent mass, friction, temperature or flexibility in other directions. These spring constants are sensitivity parameters. They have no calibration to Moore's actual bushings. The mobile-atom checks in [the motion study](motion.md#short-flexible-transmission-test) ask a different question.

## Try a design

```sh
sh scripts/build-contacts.sh
nanollm synthesize examples/briefs/assembly.json my-gear \
    --recorded examples/recordings/assembly.json --adjust-edit-prior
nanollm radial my-gear --locked --dt 0.01
nanollm radial my-gear --stiffness 100 --zeta 0.3 --dt 0.01 \
    --report mount.json --trace mount.npz
```

The NumPy archive contains a `trace` matrix and a `columns` array. For an unseated pair the command saves a failure report and produces no trajectory. Add `--cold` to seat with zero load and ramp the input over one pitch time. Use `--load`, `--pitch`, `--support`, `--span-error` and `--axial-error` to vary the operating point. These two exploratory runs used the default warm start, one meshing cycle and a 10 fs step.

| Design and duty | Mount in N/m | Peak reaction in nN | Delivered fraction | Mount heat in eV |
| --- | ---: | ---: | ---: | ---: |
| [Adjusted prediction](synthesis.md#six-designs-for-one-request), 900 pN nm, 50 ps | Fixed | 4.577 | 0.5945 | 0 |
| Same | 30 | 4.954 | 0.5881 | 1.263 |
| Same | 100 | 4.699 | 0.5975 | 1.005 |
| Same | 300 | 4.612 | 0.5963 | 0.452 |
| [Tip cuts](motion.md#fresh-crossover-study), 810 pN nm, 54 ps | Fixed | 3.810 | 0.7259 | 0 |
| Same | 30 | 3.844 | 0.7213 | 1.013 |
| Same | 100 | 3.863 | 0.7258 | 0.620 |
| Same | 300 | 3.818 | 0.7252 | 0.209 |

All eight cases passed. The softest mount increased the peak reaction on both machines. A radial degree of freedom can reduce a contact force at one instant and increase it later.

## Paired sensitivity panel

Use the eight programs and 96 installed operating cases in [the motor experiment](torque.md). Only the prescribed speed runs are comparable here. They use the same initial pose, fixed rate, signed viscous load, mounting errors and contact width multiplier. Use the previously measured prescribed motion as the fixed support control and rescore with the original mechanical criteria. Cross-check it by repeating the locked integration for starting tooth zero in each load and period group. Keep the two initial speeds and applied torque results of the motor experiment separate.

Compare support stiffness of 30, 100 and 300 N/m with damping ratio 0.3. Use each of the 24 selected smaller time steps for sensitivity. The primary quantity is the adjusted prediction's mean work credit minus the original prediction's at 100 N/m. Credit is the delivered fraction clipped to [0, 1] on passing cases, zero otherwise. Also estimate how this difference changes compared with fixed shafts. Keep paired draws of complete installations within each signed load and pitch time, using 8,192 bootstrap replicates. These are additional measurements on existing cases. They cannot count as independent new installations.

### What changed when the output could slide?

At 100 N/m the adjusted model proposal passed **67 of 96** installations, compared with **one** for its original prediction. The [mean work credit](../reports/radial.json) rose by 39.96 percentage points [37.15, 42.81]. There was just one common pass. That difference mainly measures whether the machine worked, with very little evidence on relative efficiency when both worked.

| Design | Fixed | 30 N/m | 100 N/m | 300 N/m | Work credit at 100 N/m |
| --- | ---: | ---: | ---: | ---: | ---: |
| Assembly model | 0 | 6 | 1 | 0 | 0.75% |
| Adjusted model | 58 | 63 | 67 | 65 | 40.72% |
| Search from model | 13 | 24 | 23 | 17 | 17.02% |
| Search from uniform | 17 | 30 | 31 | 25 | 23.76% |
| Manual | 14 | 14 | 16 | 16 | 8.70% |
| Stock | 0 | 1 | 0 | 0 | 0% |
| Tip cuts | 67 | 70 | 72 | 70 | 53.67% |
| Expanded search | 77 | 79 | 79 | 77 | 53.20% |

The four support columns count passes out of 96. Bracketed intervals are paired 95% bootstrap intervals. The eight rows form four matched comparisons. Each pair uses its own operating conditions.

On the adjusted design alone, the 100 N/m support recovered eleven failures and lost two passes compared with a clamp. Its mean work credit increased by 5.63 points [2.07, 9.22]. The corresponding increase in the adjusted versus original contrast was 4.88 points [1.12, 8.69]. Across completed runs with verified work, the adjusted mount dissipated 1.29 eV on average while the load took 44.22 eV. The mean RMS displacement was 0.0345 Å.

Allowing motion also helped both searches. At 100 N/m the model-initialized search still trailed the uniform start by 6.74 points [−12.65, −0.57]. The expanded search passed seven more cases than the tip cuts, but delivered 65.19% versus 71.71% on their 64 common passes.

The 2,976 new simulations used 230,941,637 integration steps. The largest relative discrepancy against the 96 repeated clamp controls was 4.42 × 10⁻¹⁶. At the smaller step, 9, 6 and 5 of 192 decisions changed at 30, 100 and 300 N/m respectively, compared with 4 on fixed axes. Both hosts rechecked the exported measurements.

### Reproduction

Complete [the motor panel](torque.md) and its export first. Rebuilds validate the original simulator and input fingerprints. Native calculations must use the same binaries as the torque experiment. The final Parquet and energy checks can run on either host.

```sh
python scripts/radial_study.py --workers 2
python scripts/radial_study.py --verify
python scripts/radial_report.py
python scripts/radial_report.py --verify
```

The [support table](../cards/atompile.md#passive-shaft-support) holds 2,880 moving trials and 96 repeated locked controls. The 960 fixed-rate control trajectories are already in `motor_response`. Include both `--torque artifacts/atompile/torque` and `--radial artifacts/atompile/radial` when packaging a subset with these tables.

### Reproducing the fixed-axis trajectory

One fixed control failed the numerical comparison in the first run. On case 8 of the original proposal, 29 ps per pitch and +1,280 pN nm, two implementations produced final ratio fractions of 1.0037293 and 1.0035665. Both rejected the assembly at a peak of 29.19 nN with a closest separation of 0.6321 contact widths. Both balanced energy to within 0.00012%.

We [repeated the 46,400 steps](../reports/contact-order.json) with just one floating-point expression regrouped. Multiplying the pair energy into the derivative of the switching function before its final division first changed torque by 1.78 × 10⁻¹⁵ eV at step two. The output angles first differed at step 13,852. Their difference passed 0.0001 rad at step 44,669. Small errors can grow over many contacts even when the net work balances.

```sh
python scripts/control_precision.py --report artifacts/contact-order.json
```

For the comparison with prescribed speed, keep the same order as the original fixed-rate implementation for both moving and locked axes. Compute the switch derivative before multiplying by energy. On this machine the eight compared columns then matched exactly at all 46,401 samples. For the two torque-driven comparisons, both use the original shared-idler arithmetic. The [repeat](../scripts/control_precision.py) compiles its variant in a temporary directory. The exact first differing step can depend on compiler and architecture.

We archived the incomplete run and restarted the two support panels using the new build. Neither the tolerance nor the planned measurements changed.

## Release both constraints

What can slip through two separate tests? In one, a [constant torque](torque.md) replaces the speed controller. In the other, a spring replaces the clamp on the output shaft. A mobile follower changes the next contact, so a third simulation must let the motor and output guide respond to each other.

For this [follow-up](../configs/coupled.json) keep all eight designs and all 96 installations from the motor experiment. Keep its load, starting angles and angular velocities, duration, approach to integration and acceptance criteria. Use the same support stiffness of 100 N/m and damping ratio of 0.3 as in the primary spring comparison. Neither the input nor output angle is prescribed. Zero outward speed and zero spring extension at release are initial conditions. Count guide heat separately from useful output. Both support reactions must stay within the limit. Check work against changes in the energy of the contact, both moving rotors, the translating follower and the spring.

The primary question uses the 768 **warm** starts. Among those passing the original fixed-speed test and **both** single changes, how many fail when we make the two changes together? Estimate the fraction over design and installation pairs. Resample installations within each speed and signed load, retaining all eight designs together. A zero denominator is undefined. In the fixed-speed runs the 0.30-tooth maximum phase error already guarantees the speed bounds over 16 pitches. Total displacement can miss by at most 0.60 teeth and the last eight pitches by at most 0.60.

Also repeat the torque starts from rest, and repeat the same 24 installations at half step for all designs. From rest the motor switches on at time zero while the gears have no kinetic energy. Keep the four predeclared design comparisons. Credit is the fraction of ideal work delivered, capped at one and set to zero on failure. Distinguish that from delivery per unit of positive motor work and depleted initial energy. Use the same installation resamples for all comparisons. These repeated measurements on a known panel cannot be used to select a new design or as evidence about unseen rotors.

### A failure the separate tests missed

In the [joint measurements](../reports/coupled.json), 108 of 768 warm starts passed the original test and both changes separately. **25 of the 108 failed when both changes were active**, a miss rate of 23.15% with a paired 95% interval of 17.00–28.97%. All 25 fell outside 90–110% of the requested speed over the second half. Two also exceeded the support limit and two violated clearance. A case can have multiple violations.

| Fixed design | Passes before combining the changes | Of those, failed together | Joint passes, warm / 96 | Joint passes, rest / 96 |
| --- | ---: | ---: | ---: | ---: |
| Original proposal | 0 | 0 | 0 | 0 |
| Corrected proposal | 20 | 7 | 18 | 12 |
| Model-guided search | 3 | 3 | 0 | 0 |
| Uniform search | 2 | 2 | 1 | 0 |
| Hand edit | 2 | 2 | 4 | 6 |
| Intact at the hand mount | 0 | 0 | 0 | 0 |
| Tip cuts | 44 | 2 | **53** | **36** |
| Expanded search | 37 | 9 | 34 | 21 |

The right two columns include successes that missed earlier tests. For the corrected proposal, 13 of the 18 warm passes had survived the three earlier tests. The other five appeared only after changing both constraints or had failed one of the separate tests.

The correction gained 15.63 percentage points in pass rate over the original proposal across both starts [11.98, 19.27]. Expanding the earlier beam search lost 17.71 points against its tip cuts [−23.96, −10.94]. Halving the time step changed 9 of 384 decisions. The 192 clamp controls repeated the original fixed-axis torque results within 2.46 × 10⁻¹⁶ maximum relative error for the checked quantities. The [paired training experiment](library.md#will-a-real-motor-constraint-change-which-gears-the-model-picks) uses the joint dynamics to teach a separate policy.

### Try the torque source and spring together

Use the same `my-gear` as [above](#try-a-design). Omitting `--stiffness` on `torque` leaves the shaft clamped as in the [motor control](torque.md). With a spring the first 14 columns remain the same. The remaining three are shaft displacement, radial velocity and cumulative guide heat. A positive displacement opens the gap.

```sh
nanollm torque my-gear --dt 0.01
nanollm torque my-gear --stiffness 100 --zeta 0.3 --dt 0.01 \
    --report joint.json --trace joint.npz
nanollm torque my-gear --stiffness 100 --zeta 0.3 --dt 0.005
```

[Both shafts accelerate freely](../src/nanollm/transmission/coupled.c). Each step applies half an impulse from both contact torques, the constant motor torque, the radial contact force and the spring. Advance halfway, decay the output's angular and transverse velocities exponentially, then finish the drift. Rebuild the interactions as needed before the final half impulse. [Tests](../tests/test_coupled.py) compare the trajectory to direct summation at every step and the fixed-axis limit to the earlier [motor kernel](../src/nanollm/transmission/torque.c).

The adjusted example carries a 450 pN nm motor torque over 800 ps. The shaft moved between −0.0642 and +0.0705 Å. Releasing the guide reduced peak reaction and raised the late output speed. The lowest speed accepted is 90% of target, so **all three trials failed**. These are unperturbed checks outside the panel.

| Support | Step in fs | Peak in nN | Late speed vs target | Useful work in eV | Guide heat in eV | Delivered fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 10 | 5.9179 | 85.76% | 31.125 | 0 | 0.9821 |
| 100 N/m | 10 | 4.9779 | 88.53% | 30.625 | 0.976 | 0.9664 |
| 100 N/m | 5 | 4.9777 | 88.53% | 30.625 | 0.976 | 0.9664 |

### Measure the matched panels

Use the same compiled kernels as in the two parent studies. Finish the [motor study](torque.md#reproduction) and the [support measurements](#try-a-design) before exporting the joint diagnostic.

```sh
python scripts/coupled_study.py --workers 2
python scripts/coupled_study.py --verify
python scripts/coupled_report.py
python scripts/coupled_report.py --verify
```

The [exporter](../src/atompile/coupled.py) checks each release against the corresponding fixed-axis motor trial, then recomputes the signs, kinetic and spring energy changes, load and guide dissipation, elapsed time and late speed, support limits and verdicts. It tests the combined integrator with a clamped shaft on tooth zero for both starting velocities. Those 192 controls are separate from the 1,536 main and 384 refined measurements. See the [dataset joins](../cards/atompile.md#combined-motor-and-guide-motion).
