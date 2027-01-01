# A gallery of atomic machines

[Inspect 21 machines in 3D](../../site/README.md) · [Check two launches per drawing](../../docs/gallery-motion.md)

[Shaping the spokes](#what-shape-does-a-search-keep) · [Changing the mass limit](#when-do-regular-openings-win) · [Before and after one push](#does-one-push-change-the-gear) · [Moving eight carbons](#can-a-repair-keep-the-original-shape) · [Repairing a gear](#how-much-material-must-go-back) · [Driving a load](#put-the-gears-to-work) · [Changing the teeth](#which-teeth-matter) · [Try the benchmark](../benchmark/README.md)

The drawings here come from atomic coordinates derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). All tests are simulations. Open the linked viewers from a local checkout to change a design or replay a load. The pictures and studies are also readable directly on GitHub.

## What shape does a search keep?

![The original wheel, a wheel that lost two direct spokes and one that kept all six. Orange marks the edges of the cuts.](evolution.png)

Give a search 3,100 carbon sites to edit. Ask it to remove 10% of the mass of a pair of gears. It can reach inside the body and thin either face. Nobody tells it how many spokes to keep.

The search for the middle drawing used a map of deformation in the starting gear. It lost two paths to the shaft. On the right the search recomputed the map after each cut. It preserved all six spokes and opened up space between them. In a static twist test the two retained **46.38% and 69.81%** of the starting stiffness. Both missed the target of 80%.

[Step through the cuts](evolution.html) · [Compare the three seeds](../../docs/body-topology.md#did-updating-the-map-help) · [Reconstruct the atoms and bonds](../../docs/body-topology.md#reproduce-the-selected-atom-sets)

## When do regular openings win?

![Repeated circular openings beside individually removed sites at two mass limits. Color below each drawing shows the missing material.](paths.png)

Now push the rim at two opposite locations. Move the pushes around the gear and score the weakest direction. Let one search place identical circular openings and another add or remove individual sites. At 94% of the original mass the second search produced a nearly regular pattern on its own. At 92% the gaps were less uniform.

At the **92%** limit, the free design had **26.38%** greater minimum stiffness in a spring model. It used a little more of the allowance. Restricting it to the actual mass used by the regular design still gave an **18.41%** advantage. At **90%** four regular openings won.

At **94%**, only the regular design passed all eight atomistic tests. At **92%**, the regular design bent too far every time. The gear with nine uneven openings stayed in range and recovered every time. The complete pair was [2.11% lighter than the best passing regular pair](../../docs/load-paths.md#which-gear-was-lightest-after-the-load-test).

[Inspect the ten drawings](paths.html) · [Read the mass and stiffness comparison](../../docs/load-paths.md#which-shapes-reached-the-atomistic-test) · [Get a drawing as atoms](../../docs/load-paths.md#open-a-drawing-as-atoms)

## Does one push change the gear?

[![The left edge of a sixteen-tooth gear stays displaced after the first push. A second push returns to the new starting position.](settling.png)](settling.html)

A different irregular gear under the **96%** cap passed 23 of 24 independent tests. On one push, 952 atoms stayed more than 0.01 Å from their original positions. Most of the remaining motion was perpendicular to the gear face.

Use the released position as a new starting point and the same design passes **24 of 24**. It takes one extra push and leaves just 0.232 millidegrees of headroom at the tightest limit. The initial shift is still there. Try measuring both releases from the original position, then look at the two hydrogens that moved most.

[Compare the two pushes](settling.html) · [Trace the moving atoms](../../docs/prepared-gears.md#where-did-the-gear-settle) · [Test without resetting](../../docs/load-sequences.md)

## Can a repair keep the original shape?

[![An orange chain at 132 degrees moves to an opening at 71 degrees. The purple patch lies on a tooth on the left.](carbon-map.png)](carbon-map.html)

Keep the same mass. Move just eight carbon sites from one opening to another. **Edit 19** fills a gap near the top of the wheel. The problem was on the left, at the tooth marked in purple. Its local shape stayed close to the starting shape through all 24 independent tests without a settling push.

Open the viewer and switch to edit 20. It cuts the same chain and puts it back in a different opening. Both repairs pass. Edit 19 has slightly more room before hitting the twist limit. The trained models chose edit 63, which had no resolved result during the push. We found these four successful repairs by examining all 88 allowed swaps after the first simulation.

[Rotate the gear and compare 88 edits](carbon-map.html) · [Check the four repairs](../../docs/steady-patch.md) · [Compare model choices](../../docs/return-exchange.md) · [Follow repeated loads](../../docs/repair-sequences.md)

## How much material must go back?

![The hollow gear and a close view of two six-carbon chains joining the top of the right spoke.](two-chains.png)

A compliant gear must bend enough, stay within its travel limit and return. This one bent too far. Restoring **two six-carbon chains** supplied just enough support. The completed pair weighs **113,662.578 Da**, 16.63% less than the reference. In AIREBO, its largest deflection was 39.913 millidegrees against a limit of 40.

That leaves little margin. Removing the torsion term took it to 40.704 millidegrees. With AIREBO-M the unloaded structure reached a numerical stop before the load test. Its performance under that interaction remains unresolved.

[Toggle the repairs](chains.html) · [Compare the subsets](../../docs/five-chains.md#how-many-chains-were-necessary) · [Check the second force model](../../docs/paired-chains.md#did-the-lightest-repair-survive-the-second-test)

For a different failure, [watch a rim after release](return.html). The sector opposite the push accounts for **71.1%** of the remaining squared displacement on this example. [Inspect the saved states](../../docs/rim-recovery.md#which-gears-returned) or [download the saved states](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-responses).

## Put the gears to work

[![A tilted view of the compact CD repair beside the S8 driver, with the shafts 7.932 nm apart.](compact-cd.png)](limits.html)

Trim the teeth on the two-chain repair above and the pair weighs **112,412.754 Da**. It still bends and returns in the static test. But the shorter teeth change how it starts. With a 925 pN nm brake and the shafts moved closer, it passes 21 of 32 starts driven at a prescribed speed and none driven at constant torque.

[Choose a mass and size budget](limits.html) and inspect 53 measured designs. Select **Flex only** to find CD. [Compare the requirements](../../docs/machine-catalog.md#try-the-smaller-followers) or [check why the starts failed](../../docs/compact-drive.md#what-happened-on-the-brake).

![Eight-tooth driver in blue, sixteen-tooth follower in orange and hydrogen caps on the surface.](adjusted.png)

This **15,104-atom pair** is one of six designs for the same request. The [GPT-OSS-120B proposal](../../reports/assembly-example.json) uses a correction for how often each cut appeared in training. It passed 9 of 15 operating conditions, including the nominal run. The body searches above used mechanical solvers to guide edits.

[See all six machines](learned.html) · [Read the design brief](../briefs/assembly.json) · [Download the coordinates](adjusted.xyz) · [Get the connectivity](adjusted.mol) · [Compare the results](../../docs/synthesis.md#six-designs-for-one-request)

Three more tests separate the choice of shape from the choice of mounting and motor.

| Try this | Look for | Evidence |
| --- | --- | --- |
| [Compare installations](installations.html) | A fixed self-play machine passed all four starts in **149 of 192** installations. The best starting machine passed 124 with the same tooth cuts. | [Shaft placement and failures](../../docs/permanent.md#which-machine-worked-on-new-installations) |
| [Change the drive](drives.html) | On that 15,792-atom transmission choose Reverse from rest, then Closest atoms. The steady motor reaches 92% of target speed. The closest approach and support force both break their limits. | [Repeat the start](../../docs/two-drives.md#run-one-transmission-on-cpu) |
| [Change the mounting](shims.html) | Correction E raises the number of installations passing all eight starts from 10 to 23. The learned tester repeatedly found a weakness on reverse starts. | [Shims](../../docs/shims.md) · [Measurements](https://huggingface.co/datasets/nicktitterton/atompile/tree/shims) · [GPT-OSS adapters](https://huggingface.co/nicktitterton/nanollm/tree/shim-players) |

## Would the same shafts work for four different gears?

Give the same S8 driver four followers. At 81.5 Å separation and −5.75 Å shift, **three trimmed wheels pass all 16 short starts**. Move the shafts 1 Å closer and one drops to 12. To see which wheel and which positions failed, run this command from the repository root with Python 3.11 or later.

```sh
python examples/assembly/placements.py --at 80.5 -5.75
```

Read `FR` as a pass in both directions and a dot as a miss. Omit `--at` for the selected settings, or use `--csv` for all 624 starts per gear. The [comparison](../../docs/common-drive.md#which-placements-survived-the-short-test) includes the intact H16 and every failed trial.

## Did the launch last?

Move the axes of [two prepared gears](../../docs/shaft-spacing.md#did-moving-the-shafts-help) 2 Å closer. At position 3, turning forward, the first interval passes at both step sizes. When does the follower drop below 90% of the target speed?

Run from a checkout with Python 3.11 or later. The [reader](spacing.py) checks both report hashes, then reconstructs the four kinds of motion fault seen in these records. It needs only the standard library.

```sh
python examples/assembly/spacing.py
python examples/assembly/spacing.py --all > spacing.csv
```

The summary covers 16 held-out starts on Move 42. In the `either` row a fault counts if either step saw it, while `first_clear` and `all_clear` require success at both steps. The full CSV includes both drawings, all positions and three setup angles. Filter for `both-34-042`, `3`, `cold_forward` and `nominal`. The first miss in `late_speed_ratio` moves from interval three to two when the step decreases from 5 to 1.25 fs.

## Do the same starts work nearby?

[Sliding the follower along its shaft](../../docs/axial-search.md#which-placement-did-the-even-positions-select) restored some starts on the separately settled shapes. Does the same tooth still work when the distance between the shafts changes by a quarter of an angstrom?

```sh
python examples/assembly/axial.py
python examples/assembly/axial.py --at 80.25 -5
python examples/assembly/axial.py --csv > axial.csv
```

The [standard library reader](axial.py) uses the [59 kB calibration table](../../reports/axial-search.json). Each map entry counts starts passing all three intervals at 5 fs. Read `0F` as forward at position 0 and `10R` as reverse at position 10. Each comparison keeps the same position and direction across **every** indicated placement. At 80.25 and −5 Å, six starts passed. Only `0F` also passed at both 80.00 and 80.50 Å.

The CSV has one row per start and placement. A one means the start passed at the origin and at all the indicated offsets. A zero means at least one failed. Blank means an offset was never measured. For example, `axial +/-1` at −5 Å needs both −4 and −6 Å. The grid has −5.75 Å in place of −6 Å. A four-corner group extends 0.25 Å toward greater spacing and 1 Å toward greater signed offset. The reader leaves gaps in the grid and never uses the reserved odd positions.

## Which teeth matter?

![The locations of five changed teeth on a gear with a close view of each tip profile.](five-teeth.png)

Each of the five edits makes the worst error larger on its own. Together they reduce the largest squared torque error by **2.40%** across the training grid. The mean error rises by 1.15%. On the [fresh grid](../../docs/fixed-rim.md#did-the-five-teeth-transfer), those five edits increased the worst error by **10.85%**. Switch grids to see why the repeating design wins there.

[Try the puzzle](tooth-puzzle.md) · [Test all 32 combinations](five-teeth.html) · [Inspect the worst load](../../docs/fixed-rim.md#which-of-the-five-teeth-matter)

A warning from a [different pattern](patterns.html) illustrates why the grid matters. Its RMS error was **3.09% lower** than a repeating tooth at the sampled angles and **5.24% higher** when the test used four times as many angles. [Inspect the points between samples](../../docs/mixed-teeth.md#what-happened-between-the-sampled-angles). In a [finer search](../../docs/angular-resolution.md#did-the-finer-grid-help) the pattern `0011100033101000` cut midpoint error by 0.14% overall. It improved one direction and worsened the other.

---

[AtomPile data](https://huggingface.co/datasets/nicktitterton/atompile) · [Trained adapters](https://huggingface.co/nicktitterton/nanollm) · [Seven practice events](../../docs/machine-practice.md) · [Study index](../../docs/INDEX.md) · [CAD license](../../third_party/Diamond_Machine_Parts.LICENSE) · [Release and reuse terms](../../RELEASE.md)

## Did the motor help?

At the same 79.5 Å placement, how much does a controller change the outcome? [Compare the two archives](speeds.py) at identical starting states with standard Python. Inspect one case, then see all 16 reserved starts and export the full nominal panel.

```sh
python examples/assembly/speeds.py --position 9
python examples/assembly/speeds.py --position 11 --direction reverse
python examples/assembly/speeds.py
python examples/assembly/speeds.py --all > speeds.csv
```

At position 9 forward, find the six `live` rows. The 5 fs trajectory misses the late speed requirement in interval two. Its mean speed over that whole interval still reaches 90.02% of target. The last half reaches just 89.38%. The third interval is clear again, but `clear_so_far` stays at zero for this drive.

`every12` uses six pairs of speed readings, `live` reads every 0.5 ps and `clock12` uses a fixed recording. Compare those with `constant` torque. The CSV has 1,536 rows across two gears, 16 positions, two directions, two timesteps, four controls and three continuous intervals. Each summary fault counts a start once even if it occurred several times. See [the full report](../../docs/prepared-feedback.md#did-feedback-keep-a-prepared-gear-running) for the test criteria.
