# Can the same gear start both ways?

At each of 16 positions, the [step 33 gear](trim-service.md#can-step-33-start-under-load) could start under steady torque in **exactly one direction**. All 16 misses exceeded the support force limit. A gear can coast across a gap before it hits the next tooth. Can choosing the angle at rest reduce the impact?

This [follow-up](../configs/start-angle.json) uses the known step 33 outcomes. We included [move 42 at step 34](trim-exchange.md) because it passed all eight static tests at lower mass. We selected it while the [drive study](exchange-drive.md) was running. Free 92 and Ring 94 are the two controls from [Service Motion](service-motion.md). All four pairs have the same outer teeth. The repeated drawings test transfer across interiors and inertia, with no independent sample of teeth.

## Keep the start fixed or choose it for one direction

Keep the driver fixed at its original position. Set the follower at rest, then release it as the motor applies a steady signed 535 pN nm. There is no holding torque during the launch. Keep the viscous brake rated at 1,070 pN nm, the shaft spacing, the axial shift and all 16 positions. The signed values below refer to external torque on the follower **before** launch. Positive input turns the follower in the negative direction.

| Method | Starting angle | Must the operator know the intended direction? |
| --- | --- | --- |
| Unloaded | Existing contact energy minimum at zero holding torque | No |
| Middle | Angular midpoint of the equilibria at +1,070 and −1,070 pN nm | No |
| Quarter | Equilibrium at 267.5 pN nm with the sign of the motor | Yes |
| Full | Equilibrium at 1,070 pN nm with the sign of the motor | Yes |
| Opposite | Equilibrium at 1,070 pN nm with the opposite sign | Yes |

Middle places the gear at **the same angle** for both commands at a given tooth pair. A fixture must hold that angle until release. The last three methods permit different angles for the two commands. Full versus Opposite checks whether the choice of side matters at the same nominal holding torque.

## Account for setup

From the unloaded angle to each chosen angle, sample the direct arc at 257 evenly spaced positions including both ends. Save the contact energies, minimum separation ratio, force magnitudes and torques at both shafts. Reject setup if any sampled support force exceeds 8 nN, the separation ratio falls below 0.68 or the absolute offset exceeds 0.30 pitch. Count an unresolved seat as a miss.

Add every positive increment in contact energy on this path to the usual supply estimate for the launch. Keep the original 80 eV cap. Do not subtract downhill work. Charging for preparation and then retaining the motion charge for any drop in stored energy can count some work twice. Sampled static forces and work do not include inertia or losses of a positioning device. There is no claim about the cost or practicality of building one.

## Decide before measuring

The primary comparison is **Middle against Unloaded on step 33**. Compare the number of cold torque starts passing at both 5 and 1.25 fs. Report individual gains and losses and how many of the 16 positions support both directions. Compare Full separately with Unloaded and Opposite. Repeat the same comparisons on move 42 and the controls.

The complete panel has 4 drawings × 5 settings × 16 positions × 2 directions × 2 step sizes, or 1,280 attempts. Reproduce it in reverse group order on the same Spark. Match the unloaded controls to the original records. Reuse each drawing's 32 moving torque and 64 prescribed-speed starts unchanged. A qualification requires all 128 starts at both steps, plus all eight original static tests. Keep direction-dependent preparation separate from a common angle. Never use the new results to replace the published scores for the unassisted starts.

## Which side does the unloaded gear touch?

The [setup scans](../reports/start-angle-plan.json) are identical across four drawings at the same tooth position. The five angles in each `equilibria` array use tooth pitches, in order of holding torque 0, −1,070, +1,070, −267.5 and +267.5 pN nm. One pitch on the follower is 22.5°. The two full-load equilibria are **5.82° to 7.53° apart**. The unloaded gear sits within 0.15° of one of them. The other side is at least 5.71° away.

On step 33 the nearer side matches the one direction that passed at all 16 positions. We noticed this relationship **after** seeing the step 33 failures. Before reading the separate launch report on move 42, we predict that the same rule will identify which cold torque starts pass there. Predict reverse only at positions 2, 5, 10, 11 and 13 and forward only elsewhere. Score those 32 original starts individually. This is a transfer between two closely related drawings. The angular gap gives the prediction, without contact velocities or knowledge of the new inertia.

Rebuilding all 64 sets of five equilibria twice on the Spark gave 16 distinct scan digests with no unresolved seats. Passing the usual unloaded angle through the separate integrator path reproduced two earlier launch records exactly, one per step size. The [native integrator](../src/nanollm/transmission/torque.py) and contact kernel are unchanged.

## Reproduce the setup and the launches

Use the [workshop environment](../AGENTS.md#checks) with the original CAD and compiled kernels. The [runner](../scripts/workshop/start_angle.py) checks the full drawings against the original studies. The four simulated interiors need the same external tools as [Exchange Drive](exchange-drive.md#reproduce-the-test). Run `plan` before `validate` when creating a fresh plan. Each traversal uses the same new working directory. Completed groups can be resumed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
task=scripts/workshop/start_angle.py
fixed=8e67b1bedbf3d0ba6fd9b83025e73efbd27b404b5a771fa33370e61a90f868ae
python "$task" validate
python "$task" measure --root "$RUNS" --workers 4 --plan "$fixed"
python "$task" repeat --root "$RUNS" --workers 4 --plan "$fixed"
```

Use `verify` on both traversals with the same `--root` and `--plan` plus `--exchange` and the SHA-256 of the Exchange Drive report. The `record` phase creates new output files. The `check` phase uses the compressed launch summaries and sampled paths without rerunning the integrator.

## Did the nearer side predict the outcome?

**All 32 predictions agreed** with the [original cold torque starts on move 42](exchange-drive.md#did-the-six-carbon-repair-pass). Each position again passed on just one side. The [prediction](https://github.com/NTitterton/atompile/blob/bd09451b0f1b4b9e9e0a43ea0937e83bc3841e5f/docs/start-angle.md#which-side-does-the-unloaded-gear-touch) was recorded while the original drive study was finishing, before reading its results. The [replay test](../tests/test_start_angle_run.py) checks the near-side rule against the signed launch records.

This transfer is narrow. The surface atoms match and the scanned contacts at each tooth pair are identical. A copy of the earlier pass pattern would also be right on every start. Changing the angle itself is a stronger test of the explanation.

## Did one angle work in both directions?

**Yes for step 33 and move 42.** On the primary drawing, step 33, Middle gained 16 cold starts and lost none. The [six-carbon repair](exchange-drive.md#did-the-six-carbon-repair-pass) did the same at lower mass. Each went from one successful direction per tooth position to both directions at all 16 positions. With the 96 unchanged launches that makes **128 of 128** for each design. Each already passed the eight static tests.

The table counts successful cold torque starts out of 32. Require the same start to pass at both 5 and 1.25 fs. The two steps always agreed on whether these starts passed.

| Pair | Unloaded | Middle | Quarter | Full | Opposite | Positions working both ways with Middle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 33 | 16 | **32** | 32 | 32 | 3 | 16 |
| Step 34, move 42 | 16 | **32** | 32 | 32 | 3 | 16 |
| Free 92 | 16 | 31 | 32 | 32 | 3 | 15 |
| Ring 94 | 16 | 31 | 32 | 32 | 5 | 15 |

The Middle angle depends on the tooth position. It ranges from −0.768° to +0.577° relative to the nominal mesh phase across the 16 positions. At each one, **the same setting** works for both commands on the two trimmed gears. A fixture still has to hold this angle. The 0.30 pitch limit applies to the absolute phase during preparation. The largest absolute phase was 0.201 pitch. The travel between two legal angles may be larger.

The comparison between Full and Opposite keeps the magnitude of the setup torque fixed. Both use the same set of positions with the directions swapped. One passed 32 times on each drawing and the other passed at most five. Quarter also passed every time. The smaller holding torque needs the same knowledge of which way to start.

### What changed on move 42?

Take reverse motion from position 0. At the finer step, the unloaded pair peaked at **10.44 nN after 54.85 ps**. It also came too close. With the Middle start the peak was 5.83 nN at 31.57 ps and it passed. Over all 16 previously failed starts, every peak fell from the range 8.95–10.78 nN to 4.30–6.03 nN. Across all 32 starts the largest peak with Middle was 6.814 nN against the 8 nN limit.

The timing complicates a simple impact explanation. None of the unloaded misses reached peak force in the first 42 ps. At the finer step, the peak times ranged from 43.48 to 141.15 ps with median 55.03 ps. With Middle, 30 of the 32 starts peaked in the first 42 ps. These results show that setting the angle changes the outcome. The time of peak force alone cannot identify which tooth contact caused the failure.

The setup charge for Middle was at most 0.2532 eV and the largest sampled setup force was 0.344 nN or less. The largest follower torque magnitude along the setup path reached **1,416 pN nm**, above the nominal brake rating. A low energy charge does not show that a small fixture can supply that torque.

The following comparison covers just the **16 cold starts that passed under both methods**, matched by position and direction. The table uses the lower mean braking torque across step sizes for each success. Supply and brake work use 1.25 fs. The supply includes setup.

| Method | Mean braking torque (pN nm) | Mean supply (eV) | Mean brake work (eV) |
| --- | ---: | ---: | ---: |
| Unloaded | 973.73 | 38.27 | 37.57 |
| Middle | 976.18 | 39.02 | 38.26 |

On move 42 with Middle the minimum mean braking torque across all 128 starts and both step sizes was **960.33 pN nm**. On step 33 it was 956.48. These are rigid-motion measurements at one mounting over short trials, with the prepared angle used only for cold torque starts. The static observations come from separate flexible tests. We have no evidence here for long-term service.

### Which starts still failed?

Free 92 gained 15 starts and lost none with Middle. In reverse at position 7, it reached 89.82% of target speed over the second half of the finer run. The lower limit was 90%. Ring 94 gained 16 and lost one. Forward at position 14 now missed clearance at a separation ratio of 0.67946, just below 0.68. Neither control qualified with Middle.

The Spark completed and repeated 1,280 attempts over 430,080,000 steps per traversal. All 256 original launches matched. Every setup passed the path checks, and reversing the traversal reproduced the same [path samples and launch summaries](../reports/start-angle.json.gz). The [full comparison](../reports/start-angle.json) gives the paired gains, losses and force diagnostics. The [next test](torque-rise.md) leaves the angle unloaded and changes the command instead.
