# A smaller rim on a lighter gear

The [five-chain repair](five-chains.md) passes the static test with room for just 0.31 millidegrees more travel in the most flexible direction. Switching its follower from tooth profile 963 to 975 takes another **1,249.824 Da** off the pair and gives the smallest diameter in the [187-profile library](small-rim.md). But the two edits shift the mass center in nearly the same direction.

## Three distances to check

Measure all three from the drawing, perpendicular to the shaft. Each change is a vector. A short change can still move a gear farther off center.

| What changes | Distance for the full repair with profile 975 |
| --- | ---: |
| Intact H16 to the new tooth cut | 0.01856 Å |
| After the tooth cut to the finished interior | 0.04997 Å |
| Intact H16 to the finished interior | 0.06176 Å |

Earlier drawing rules limited each edit to 0.05 Å. Keep both limits and add the same limit for the combined change. The intact H16 itself sits slightly off center. The finished repair would be 0.08722 Å from the shaft. Report that distance too, with a second leaderboard requiring it to be within 0.05 Å.

The **mass reference** is the same 136,335.168 Da pair as in [Five Loads](five-loads.md), with the original S8 and tooth profile 963 before removing any interior material. For this comparison the total allowance is 82.5% of that pair. We count hydrogens, both rotors and no external fixture. At the smaller diameter the full repair weighs 112,586.956 Da. We need to save **at least another 110.443 Da** and bring the gear back into balance.

## Choose drawings before applying force

Keep all **28 of the 32** subsets that pass the new geometric test. The two that already exceeded a single step still do. ABC and ABCDE now also exceed the combined limit.

Starting from all five chains, list each way to cut one, two or three short carbon paths whose immediate neighborhoods are disjoint. Also list each way to move a chain into a gap of the same length. Rebuild the caps, confirm the composition and check each edit in reverse. The geometric pilot used site positions and mass moments to establish that the search could reach both balance limits. No result from a new load test enters selection.

For every distinct composition choose two designs, which can coincide.

- **Spring** selects the one predicted to resist twisting the most after rebalancing the carbon spring network.
- **Shaft** selects the one with the mass center closest to the rotation axis, regardless of predicted stiffness.

Use the [published rules](../configs/balanced-rim.json) for ties and unresolved solves. Each chosen drawing gets the same [two static cycles](compliance.md#the-design-brief) in both directions at 1,000 pN nm magnitude. Repeat every state and independently check the forces and energy derivative. A passing follower has to deflect by 20–40 millidegrees at each load and return within tolerance. Keep incomplete trials visible.

The diameter is approximately 10.4155 nm, measured over atom centers. This fixture clamps the rim as one piece and holds the hub fixed. Separate motion tests are needed to tell whether a pair can drive a brake. A pass here cannot establish how long a device would operate or whether it could be built.
