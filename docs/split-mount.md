# Will the same starts work if the shafts move?

At a spacing of 80.5 Å, the [split wheel](split-paths.md#the-repaired-start) recovered one start lost by its parent. It accounted for 99.07% of the improvement in credited brake work. The parent missed the minimum speed on that start by about 0.08 percentage points. Does the split wheel still have the advantage if the mounting is slightly different?

## What counts as a gain?

Keep the split wheel `split-e5fe5d9e31f1` and its parent `grown-032` fixed. Reuse their published nominal starts. Use [the registered comparison](../configs/split-mount.json) to count how many **of the same starts** work at all three spacings.

| Profile | Shaft spacing in Å | Motor start | Measurements per wheel |
| --- | ---: | --- | ---: |
| Closer | 80.25 | Feedback | 64 new |
| Chosen | 80.50 | Feedback | 64 reused |
| Farther | 80.75 | Feedback | 64 new |
| Immediate | 80.50 | Full torque | 64 new |

All settings use the same −5.75 Å axial offset. Seat the gears at each of 16 opening positions. Start from rest in both directions. Each sign has to pass at 5 fs **and** 1.25 fs. A start must make it through three consecutive intervals of 672 ps under a brake rated at 1,070 pN nm. Keep the [Common Drive](common-drive.md#same-brake-same-motor) motor, settings and 80 eV supply limit per interval. The 535 pN nm motor normally receives feedback every 2 ps over the first 84 ps.

- **Primary.** The split wheel must keep more of the 32 starts across all three feedback settings than its parent. A tie falls short.
- **Stricter comparison.** Also require all 32 on the split wheel and higher mean brake work per kDa over the 96 starts. For each start at each spacing take the smaller mean work per interval on the two grids. Either failure earns zero.
- **Control.** Apply full torque immediately at the chosen spacing, using the same seated state. This measures dependence on the controller. Score this separately. Track opening 1 forward at every setting.

The nominal measurements informed this question. These are samples at three spacings on two related drawings. The rigid model captures the effect of the supports on inertia and contact timing. It omits bending during motion.

## Two additional starts across all three spacings

**The split wheel kept 30 of 32 starts, compared with 28 for its parent.** It meets the [registered primary rule](../configs/split-mount.json). It misses the all-32 target. The two wheels share 26 starts. The split wheel gained opening 1 in both directions and 4 and 15 in reverse. It lost 0 and 3 in reverse. A placement that must work both ways has 14 choices on the split wheel and 13 on its parent.

| Launch condition | Parent | Split | Starts where the grids differ, parent / split |
| --- | ---: | ---: | ---: |
| 80.25 Å with feedback | 31 | 32 | 0 / 0 |
| 80.50 Å with feedback | 31 | 32 | 0 / 0 |
| 80.75 Å with feedback | 29 | 30 | 2 / 1 |
| Same start at all three | 28 | 30 | 2 / 1 |
| 80.50 Å at full torque immediately | 16 | 16 | 0 / 0 |

At 80.75 Å every failed feedback start was in reverse and missed the late speed range. Each of the three disagreements occurs there. At opening 0 in reverse, the split wheel reached 89.9763% of target over the second interval’s final half at 5 fs and 90.9949% at 1.25 fs. The threshold was 90%. At opening 3 the first interval missed on both grids, with 89.1003% and 89.0314%. The original problem at opening 1 forward stayed fixed on the split wheel. Its parent missed at 80.25 and 80.50 Å but passed at 80.75 Å.

**The size of the lead depends on time resolution.** Applied to each step independently, the three-spacing count is 30 to 30 at 5 fs and 31 to 28 at 1.25 fs. The registered rule demands success on both and credits zero if either fails. It gives the split wheel 94 of 96 individual feedback cases versus 91 of 96. Mean credited work per interval rose from 0.296684 to 0.306541 eV per kDa, up 3.32%.

How much of that gain came from improving an already working start? Before dividing by mass, mean credited work increased by 1.19822 eV per case. On the 89 cases that passed on both wheels the split wheel led in 56, with an average change of just +0.01201 eV across the 89. Those cases account for 0.93% of the overall work difference. Almost all of it comes from changes in which launches get credit.

The switch in motor startup mattered more here than the interior edit. With full torque from rest the same 12 forward and four reverse starts worked on both wheels. No opening worked both ways. All 16 rejected starts per wheel crossed the support limit and 11 also crossed the clearance limit.

The [measurement report](../reports/split-mount.json) includes the paired counts, per-step outcomes and comparison with immediate torque. Repeating the 384 new integrations in reverse order reproduced every record. An independent pass over the [motor records](../reports/split-mount.json.gz) and 128 nominal integrations reproduced all accepted starts and the mean credited work. Each of the two new traversals used 387,072,000 integration steps. These related simulations cannot establish a continuous tolerance range.

[Finer Mount](finer-mount.md) follows the three changes of grade by adding a 0.625 fs step to every feedback case.

## Reproduce the comparison

The [runner](../scripts/workshop/split_mount.py) verifies the earlier signed tests and both sets of nominal drive data. The [scorer](../src/atompile/split_mount.py) retains each launch identity and the failures on each integration grid. The two new traversals reverse the order of wheels, settings, starts and directions on the same Spark. Each has 384 new integrations with at most 387,072,000 time steps.

Use the [native contact kernels](../AGENTS.md#checks) and the original project files. Keep the previously published Split Drive and Light Drive archives. To remeasure, start in a copy without the two new Split Mount result files and choose a fresh folder.

```sh
export PYTHONPATH=src
job=scripts/workshop/split_mount.py
for phase in inputs control measure repeat record verify
do
    python "$job" "$phase" --root runs/split-mount --workers 6 || exit 1
done
```

With the two output files already present, use `python "$job" check --sha256 "$SHA"` where `SHA` is the digest of `reports/split-mount.json`. This checks every trajectory and score without integrating new ones.

## Replay a drive at three spacings

[Download Split Tolerance](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-tolerance) to replay the measured drives and inspect the exact rotors with the [reader](../src/atompile/split_tolerance.py). The verified archive manifest SHA-256 is [`2b61a5f8cf3a8ff12860ee2556aa3b61ff53e3669bc1b9dedd2f845c8ccce598`](https://huggingface.co/datasets/nicktitterton/atompile/blob/7fb98618fa763d7c4b247b4aaa24a0740865885e/manifest.json).

Each of the two followers starts at 16 positions in each direction. The first three settings use the same controller with three different shaft spacings. The fourth uses the central spacing with full torque from the beginning. **Each test starts from rest.** A paired start must work at both time steps. The small table keeps full torque separate from the three controlled starts.

| Table | Split | Rows | What you can recover |
| --- | --- | ---: | --- |
| `tolerance` | confirmation | 64 | Each wheel’s signed openings at all four settings, the three-spacing intersection and the minimum credited work under feedback |
| `matched` | confirmation | 256 | One start at one setting. `panel` identifies the setting. `coarse_id` and `fine_id` index its two trials |
| `starts` | confirmation | 512 | Original requested position, spacing, motor, load and integration inputs |
| `trials` and `signals` | confirmation | 512 each | Seated state, grades, full trajectory summaries, boundary states and observations made by the motor controller |
| `intervals` | confirmation | 1,536 | Three consecutive intervals per launch. Look at `measured` before using an observation |
| `rotors` | geometry | 3 | Local atomic coordinates and zero-based bonds for the driver and two followers |
| `plans` | settings | 4 | Protocol, two previous reports and the new comparison, including its answers |

To compare just the start counts, run these commands from the repository root in the [CPU environment](../AGENTS.md#checks).

```sh
python scripts/download_tables.py split-tolerance --table tolerance confirmation --limit-mb 2
```

```python
from atompile import split_tolerance as t

db = t.evidence()
for wheel, signed_starts in t.coverage(db).items():
    print(wheel, len(signed_starts), signed_starts)
```

Download the complete set with `python scripts/download_tables.py split-tolerance --limit-mb 40`. Read both local atom arrays and the seated pose without a GPU or simulator.

```python
from atompile import split_tolerance as t

db = t.evidence()
parts = t.library(db)
print(t.replay(db)["decision"])
start, trial, signals, windows = next(t.shaft.records(db, "confirmation"))
release, observed = t.shaft.recover(trial, signals)
pair = t.shaft.assembly(parts, start, release)
print(start["drawing"], start["span_A"], start["step"], len(pair.z))
```

The [native contact build](../AGENTS.md#which-native-code-do-i-need) lets you recompute that launch from only the atom tables and the selected start. On the original toolchain the following check compares the full record including the commands. On another platform, small floating-point differences can accumulate during contact.

```python
from nanollm.workshop import mount_archive

predicted = mount_archive.simulate(parts, start)
print(t.encode(predicted) == t.encode((release, observed)))
```

These are related drawings. The nominal launches also appear in [Split Gears](split-paths.md#rebuild-a-split-wheel) and the parent’s in [Light Machines](light-drive.md#rebuild-all-126-gears). Count those once and keep related measurements together when splitting data.

[A third time step](finer-mount.md#two-more-starts-across-all-nine-settings) preserved the two-start lead under the joint rule. At 0.625 fs alone two reverse starts on the parent recovered and the lead was one.

[Explore the signed starts offline](../site/README.md#inspect-a-shaft-tolerance). Choose a position on the Split Paths start map, compare the interval readings at each spacing or download the measurements as CSV.
