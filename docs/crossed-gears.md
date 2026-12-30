# Will a different interior change which teeth work?

One proposal in [Indexed Motion](indexed-motion.md) changed the cuts on individual teeth. At 925 pN nm its approximate contact model predicted 119 successful starts out of 128, against 111 for a repeated cut. That search used a single, light interior. Two other interiors had already passed [eight independent pushes and releases](service-loads.md) at 1,070 pN nm, with a different set of teeth.

Install the **same two tooth patterns on all three interiors**. Keep the axle spacing, shaft register, countergear and load fixed. An interior can change how a gear accelerates and how much it deforms. Test those effects separately.

## Decide what counts before testing

The [assignment](../configs/crossed-gears.json) fixes the selected pattern `2121011122020131` and the uniform `0000000000000000`. Digits 0 to 3 mean masks 451, 707, 835 and 899 in order. The digits run around the follower in the original H16 frame. Each cut removes 24 carbons and adds 20 hydrogen atoms **per tooth**. Changing the word changes placement, with exactly the same composition.

| Interior | How it was chosen | Mass of either new moving pair, Da |
| --- | --- | ---: |
| Free 92 | Lightest passing body with profile 963 at the middle service load | 125,494.117 |
| Ring 94 | Lightest passing repeated interior under the same conditions | 128,190.204 |
| Search 296 | Original body of the tooth search | 115,570.736 |

The two percentages refer to the **original search budgets**. Swapping the teeth adds 416.608 Da to each 963 parent. The design stage used only the earlier prediction and the existing static grades. Neither the direct launches at 925 nor the [motion of the original parents](service-motion.md) entered the choice.

For each body count how many of 128 start conditions pass on **both** integration steps. Take the difference between indexed and uniform teeth. The transfer test requires a strictly positive difference on **each** of Free 92 and Ring 94. A large gain on one cannot offset a loss or tie on the other. Search 296 is a control. Show reversals and the two drives separately.

## What stays fixed?

- Rebuild the original 963 bodies from the identified carbon sites and verify their old atom and bond digests. Map those sites through the original H16 numbering before making the new cuts. Verify the new 296 drawings against both earlier proposals.
- Check that the teeth preserve the body topology inward of 40 Å before the interior cuts. Check the entire exterior outside 32 Å after the cuts. Verify the moving mass, outer envelope, cap contacts, driver, shaft clearance and displacement of the center of mass. The 0.05 Å bound applies to the **change** from the intact structure. The absolute offset from the rotation axis is recorded separately.
- Recompute the eight rim supports and torque distribution on the actual atoms. Require identical supports, fields and exterior on all three bodies within a tooth pattern. The first sector contains 223 rim atoms instead of 219 with profile 963. The old static results cannot stand in for measurements on these teeth.
- Use the same two controls to estimate deflections from the carbon spring calculation. Mark extrapolation. Use the estimate only as a prediction check. No preloading, conditioning or reselection.

## Two different experiments

In the static test, minimize the unloaded follower, push at 1,070 pN nm on two opposite sectors, then unload. Start every signed direction from the same equilibrium. Require all eight directions to satisfy the [service protocol](service-loads.md), including solver and return checks. A stopped calculation receives no pass.

In the rigid test, use the original drawings. Run two drives, two directions, two initial speeds and sixteen tooth positions under a nominal 1,070 pN nm brake. Repeat every start at 5 and 1.25 fs. Check supply and support limits. Count the 1,536 launches once, then require agreement on an independent traversal in reverse block order. Compare delivered torque including zeros for failures. On common successes compare the work against the load and energy drawn from the supply.

For the joint ranking require all eight static passes and every start at both steps for the requested drive or drives. Report ties for the lightest qualifying pair and highest guaranteed mean output torque under 116,000, 126,000 and 129,000 Da. Show an empty result when no drawing qualifies. Compare the 963 parents separately. These tests do not model a flexing gear in continuous motion.

## Rebuild the assignment

Use the [project simulation setup](../AGENTS.md#checks) and installed reference parts. On a fresh checkout with a published plan, run

```sh
python scripts/workshop/crossed_gears.py verify
```

The `validate` mode computes the inputs without writing a plan. Use `record` only when the plan is missing.
