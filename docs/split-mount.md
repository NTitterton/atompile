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
