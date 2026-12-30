# Can the six-carbon repair drive the brake?

[Changing six carbons](trim-exchange.md#can-the-trained-designers-repair-either-trim) at step 34 repaired all three failing signs. The fixed estimate and the unbinned estimate picked it. The two trained designers missed it. We chose this case after seeing the static results. Only the launches on these four drawings are new.

## The same mass and the same teeth

Each drawing uses an S8 driver and the same 963 profile on an H16 follower. The pair weighs **122,294.479 Da**. The earlier load experiment let the follower flex. Here the shafts are fixed and both wheels are rigid. The changed part of the interior stays beyond contact range, so changing which atoms turn affects the moment of inertia without changing the contacting surfaces. The calculation cannot test a flexible gear in motion.

| Cut 34 | Who chose the edit? | Signed tests passed | Moving comparison |
| --- | --- | ---: | --- |
| Unchanged | Control | 5/8 | Same mass before the edit |
| 42 | Fixed prior and net estimate | 8/8 | Primary |
| 123 | Self-play and uniform opponent | 6/8 | Same mass after a learned edit |
| 163 | Full spring calculation | 6/8 | Same six sites restored as in 42 |

## What counts as a pass?

The [registered test](../configs/exchange-drive.json) asks if move 42 qualifies under prescribed speed. It needs **64 of 64 starts** plus all eight signed tests. Also report the same count under steady torque, and both drives together. Keep failures of the static check visible even on a successful launch. Include all three changes in the comparison with the unchanged trim. Compare each of the four to [Free 92 and Ring 90](service-motion.md) using their existing results.

- Use all 16 tooth positions, starting both ways from rest and in motion, with the existing 81.5 Å spacing, −5.75 Å axial shift and 1,070 pN nm brake rating. Prescribe the driver speed or use steady 535 pN nm input torque.
- A start needs to pass the [same checks](two-drives.md#what-counts-as-a-win) at 5 and 1.25 fs. These include speed, clearance, support at most 8 nN and supply at most 80 eV. For a complete set report the lowest mean output torque over all required starts and both steps.
- Repeat in reverse group order. Count a physical start only once. Compare output torque, brake work and supply on common successes. Keep the list of gains and losses even when the counts match.

## Reproduce the test

Use the [workshop setup](../AGENTS.md#checks) with the original drawing data and compiled contact kernels. Validation reconstructs the edits and checks the signed tests, including the unchanged parents and the other trim in the transfer study. Run the two passes in the same fresh working directory. Use `record` once for new reports or `verify` to compare the full runs against existing reports.

```sh
task=scripts/workshop/exchange_drive.py
python "$task" validate
python "$task" measure --workers 5
python "$task" repeat --workers 5
python "$task" verify
```

Use `python scripts/workshop/exchange_drive.py check` to regrade the compact records without rerunning the integrator. Rebuilding the geometry still requires the reference data. These short launches give no evidence of lifetime under repeated loading.

## Did the six-carbon repair pass?

**Yes under speed control.** Move 42 passed all eight static signs and all 64 prescribed-speed starts. Its smallest mean braking torque over those starts and the two step sizes was **1,015.42 pN nm**. At 122,294.479 Da it saves 4.29% against Ring 94, the lightest regular pattern that passed both tests, and 2.23% against Free 92. It weighs 122.126 Da less than [step 33](trim-service.md#did-removing-more-carbon-improve-the-design) and 33.677 Da less than Ring 90, which failed all eight static checks.

| Step 34 | Static /8 | Speed /64 | Torque /64 | Passes both steps /128 | Mean torque with misses scored zero, pN nm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 5 | 64 | 48 | 112 | 895.84 |
| Move 42 | 8 | 64 | 48 | 112 | 895.90 |
| Move 123 | 6 | 64 | 48 | 112 | 896.60 |
| Move 163 | 6 | 64 | 48 | 112 | 895.92 |

**The repair improved static compliance and preserved the set of successful launches.** All four pairs passed exactly the same starts as Free 92 and Ring 90. The learned change had the largest mean with misses scored zero. Its two failed static signs exclude it under this protocol.

Under steady torque every gear passed all 32 moving starts, 11 forward starts from rest and five reverse starts from rest. Each miss exceeded 8 nN. Nine also violated clearance. The finer step flagged one additional settling fault on an already failed start for move 42. There were no changes to pass decisions. No drawing qualified for steady torque or for both drives together.

### What changed on the shared successes?

Average the smaller of the two mean torque measurements for each of the 112 shared successes. For work and supply use the 1.25 fs trial on those same starts. The [paired results](../reports/exchange-drive.json) include both steps.

| Drawing | Torque, pN nm | Brake work, eV | Supply, eV |
| --- | ---: | ---: | ---: |
| Unchanged step 34 | 1,023.81 | 45.29 | 56.44 |
| Move 42 | 1,023.88 | 45.30 | 56.45 |
| Ring 90 | 1,024.78 | 45.48 | 56.98 |
| Free 92 | 1,025.62 | 45.56 | 57.12 |

The torque difference between move 42 and the unchanged drawing even switched sign under step refinement. Treat the tiny change cautiously. All 1,024 integrations repeated in reverse group order on the Spark, giving the same [records](../reports/exchange-drive.json.gz) across 346,752,000 steps per traversal. The [angle experiment](start-angle.md#did-the-nearer-side-predict-the-outcome) investigates why the cold failures persist.
