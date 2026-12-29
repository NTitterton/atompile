# Does every tooth have to be the same?

All our [earlier tooth cuts](shape-budget.md) repeated one instruction around a rotor. That forced sixteen nominally identical edits on H16, even though the CAD positions and the material supporting the teeth vary around the wheel. What if we give each tooth a choice? We found four cuts with identical mass, swept diameter and thickness. That gives **4,294,967,296 patterns** on a single indexed follower.

**4,294,949,677 patterns meet the geometric and balance checks** with the selected interior. We counted them by decomposing the drawing. This number says nothing about how many of the patterns will turn, or whether an irregular surface will be useful.

## What is allowed to change?

Use [Tom Moore’s original S8 and H16](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), with the same shaft frame, driver, ratio, mounting and caps as the [Five Loads](five-loads.md) study. Hollow the follower exactly as in [lightweight design 296](lighter-gears.md). We chose this body after its original load and recovery test. Its new teeth still need to be assessed.

Each mask removes both flank rows and three of the four rows named upper and lower. Row names refer to the original local surface directions. Paths can overlap within a tooth. We delete each selected carbon only once.

| Code | Mask | Which row is omitted from the cutting program? |
| --- | ---: | --- |
| 0 | 451 | lower+ |
| 1 | 707 | lower− |
| 2 | 835 | upper+ |
| 3 | 899 | upper− |

A pattern has sixteen such codes, starting with tooth 0 of the original aligned drawing. For instance `0123012301230123` repeats a four-tooth pattern. Rotating the pattern to a different tooth can change which carbon sites are removed. Treat those as separate possibilities.

Every finished follower has 9,362 atoms. All pairs have a moving mass of **115,570.736 Da** and a swept box of **16.9704 × 10.8515 × 4.8444 nm** measured at atom centers. The pair weighs 416.608 Da more than design 296 with mask 963. The four repeated shapes and all the mixed shapes are exact mass matches to each other. They do have slightly different moments of inertia.

## How can we check four billion drawings?

Compare the four uniform drawings. Exactly 9,170 atoms and 13,581 bonds form a shared, connected subgraph. Each tooth supplies one of four groups of 12 additional atoms, two carbons and ten hydrogens. There are 96 distinct attachment sites. Each connects to just one tooth’s variable region and has the same number of bonds into it under all four choices.

The [geometry checks](../src/nanollm/workshop/mixed_teeth.py) verify that the carbon sets for different teeth are disjoint and have no bond between them. No variable atom is closer than 14.895 Å to a variable atom of a different tooth, even across alternative choices. Thus selecting an option cannot create a new cross-tooth cap collision, disconnect the common core or change the degree of a shared site. The farthest radial and axial sites are common to all options. We still reconstruct and check each submitted design, including regenerated hydrogens, against its expected positions and element counts.

We restrict the **lateral movement of the center of mass** to 0.05 Å at each editing step. The intact drawing already has a small offset from the shaft. The displacement from that drawing and the final offset from the shaft are different quantities. This study also imposes the same 0.05 Å limit on the combined change from intact to finished.

- Since each option has equal mass, sum the differences in first moment for the sixteen teeth. Taking separate bounds on the x and y components gives upper bounds of 0.018525 Å for the tooth edit and 0.037761 Å for the subsequent interior change.
- For the combined change, enumerate the 65,536 possibilities on each half and sort the second half by x. For a fixed first half, the total x displacement is always positive. Use the largest possible absolute y to exclude all second halves that cannot exceed the limit. This leaves 1,547,614 pairs for direct comparison, including a numerical guard band.
- Of those, 17,619 exceed the limit. The maximum change is 0.050176 Å. We checked that extreme again on the complete drawing. No decision falls within 0.0000000001 Å of the cutoff.

Counting assignments by tooth index is useful because the installation and tooth register are fixed. These are neither distinct materials nor independent experimental samples. They are alternative patterns on the same lattice.

## Reproduce the count

The [inventory](../reports/mixed-teeth.json) fixes the original carbon paths for each mask at each tooth, all four repeated controls, the balance count and a digest of the excluded pattern IDs. Encode the codes in base four, most significant tooth first. Sort excluded IDs and digest their concatenated unsigned 32-bit little-endian encodings.

```sh
python scripts/workshop/mixed_teeth.py --verify
```

The drawings derive from the [same two CAD files](shape-budget.md#check-the-numbers). Retain the [original license](../third_party/Diamond_Machine_Parts.LICENSE). The spring, equilibrium and motion tests have separate assumptions. A favorable contact geometry alone cannot demonstrate strength or a functioning machine.
