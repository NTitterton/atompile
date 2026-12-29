# How much mass can a different tooth save?

If the task were to cut 10% of the mass from the S8 and H16 gears, **every one of the 34,969 allowed pairs would fail before it turned**. Removing rows on every tooth can save at most **6.83%**. None of those edits reduces the thickness of either part.

This is a limit of the [current cutting program](two-drives.md#how-much-can-the-teeth-change). We measured the finished atomic graphs from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). A different design space can move this boundary. Whether a lighter pair can mesh, transmit the required torque and stay intact is a separate question.

## Pick a budget the designers can reach

| Choice of parts | Distinct pairs | Lightest pair, Da | At most 96% of intact | At most 95% | At most 94% | At most 93% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 1 | 141,525.280 | 0 | 0 | 0 | 0 |
| [Shims](shims.md) | 1 | 136,335.168 | 0 | 0 | 0 | 0 |
| [Rebuild](rebuild.md#what-can-change) | 3 | 134,941.552 | 2 | 0 | 0 | 0 |
| Original 44 cuts on each gear | 1,936 | 131,865.376 | 99 | 41 | 2 | 0 |
| All 187 cuts on each gear | 34,969 | 131,865.376 | 12,322 | 2,190 | 91 | 0 |

The original menu already contained the lightest pair, mask 975 on each gear. Expanding the menu gave us **91** ways to stay within 94% of the reference mass, up from two. The extra options could help if the lighter gears struggle under load. There are 438 distinct masses across the expanded menu, so equal mass often leaves room for a different contact surface.

Each count is the number of unique driver and follower shapes, regardless of shaft placement. We counted one copy of each part, including the original retained hydrogens and all new caps. The budgets exclude the motor, supports and any other components absent from the drawings. A pair that cannot drive the load still counts in this table. A working-machine benchmark must test each candidate it scores.

## What changed besides mass?

| Quantity | S8 intact | S8 mask 975 | H16 intact | H16 mask 975 |
| --- | ---: | ---: | ---: | ---: |
| Carbon atoms | 3,160 | 2,904 | 8,200 | 7,688 |
| Hydrogen atoms, including caps | 1,358 | 1,214 | 3,682 | 3,394 |
| New caps included above | 0 | 160 | 0 | 320 |
| Mass, Da | 39,323.624 | 36,103.656 | 102,201.656 | 95,761.720 |
| Swept diameter, Å | 67.892 | 63.412 | 108.629 | 104.155 |
| Thickness, Å | 47.746 | 47.746 | 34.745 | 34.745 |
| Polar moment, million Da Å² | 12.884 | 9.917 | 97.581 | 81.204 |

Removing material far from the axis reduces the polar moment substantially. It drops **23.0%** on S8 and **16.8%** on H16. This affects how the gears accelerate. It says nothing by itself about contact, useful work or energy losses.

Swept diameter is twice the greatest distance from an atomic center to the specified shaft axis. Thickness is the difference between the extreme axial coordinates. These describe the centers over an entire revolution of each rigid, unmounted gear. Allow for finite atom sizes, shaft spacing, axial offsets, mounting error, motion under load and clearances before using them as package dimensions. On each rotor, the cuts produce nine diameters and one thickness at the reported precision. Nine cuts attain the smallest diameter, including mask 975.

## Check the numbers

The [script](../scripts/workshop/shape_budget.py) reads the two bundled drawings and verifies their digests and notice. It recovers the canonical cut for each distinct set of removed sites. For each finished part it checks that the original sites and added hydrogens account for all atoms, then cross-checks mass, center of mass, radius and moment with the simulator’s rotor representation. The mass convention is 12.011 Da per carbon and 1.008 per hydrogen. Integer millidaltons avoid ambiguity exactly at a limit.

From a checkout with the base Python package, run the following on CPU. No model or trajectory files are needed.

```sh
python scripts/workshop/shape_budget.py
python scripts/workshop/shape_budget.py --verify reports/shape-budget.json
```

The [report](../reports/shape-budget.json) includes the 374 measurements, mask IDs, original menu flags and pair counts. The exact check includes rounded geometry and inertia. Floating-point libraries can differ in the last digits. The Spark produced the same report twice. No installation observations, test outcomes or model scores entered the calculation.

For the [proposed benchmark](../project-design.md#what-belongs-in-the-benchmark), first test work and reliability on public practice cases at reachable mass budgets. A 90% budget would be an explicit challenge to go beyond the row library. For example, keep the contact faces and shaft interfaces fixed and vary the material that connects them. Compare with a regular cut at the same mass. Test flexibility before giving credit for removing load-bearing material.

The [first follow-up on the body](body-cuts.md) kept the original tooth profiles of the Shims machine and changed the material connecting the shaft and the rim. Both searches reached a 10% mass saving before grading motion.
