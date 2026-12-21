# AtomPile Cycle Play

Pick one placement for two rigid hydrocarbon gears, then see how much work it delivers over an entire engagement cycle. Each request offers the five highest-ranked placements from the GPT-OSS-120B v1 placement model, 36 short checks summarized per option and four longer trials per option. Failed designs stay in the data. The default table contains the entire game in a single row.

{{COUNTS}}

## Read one game

```python
from datasets import load_dataset

folder = "./cycle-play"
episodes = load_dataset(folder, name="episodes", split="train", streaming=True)
row = next(iter(episodes))
print(row["prompt"])
for choice in row["proposals"]:
    print(choice["code"], choice["short"]["all_passed"])
    for t in choice["trials"]:
        print(t["condition"], t["delivery"], t["failed"])
```

## Which fields can the players see?

- Start with `prompt`, the ranked `code` strings and their `logp` values. The probabilities cover the 75 legal placements before truncation. The first five generally carry less than the full probability mass. Keep leading zeros. The digits select spacing, axial position and tooth offset in the request's local menu.
- A player with a simulation budget may also see `short`. Using each of the 36 operating points once per placement costs 180 short checks per request. The prompt includes its original trial at code 220. These observations use the short two-pitch test.
- Keep `trials` and the `motions` table private until both players have chosen. Long outcomes for unchosen actions make counterfactual comparisons possible. Keys and detailed settings are for joining and auditing. The `id` matches the drive record in the `play` split of AtomPile Machines. The original request may name a different objective. The league reported here always rewards credited delivery across four complete-cycle conditions.

The [short columns](provenance/short.json) cover all short tests, nominal only, each spacing error, overload and the other pitch speed. Each group gives mean pass fraction, delivered fraction with failures zero, completion fraction, reaction relative to the support limit, absolute ratio error, peak phase error in teeth, minimum gap relative to contact diameter and utility. Errors are capped at three times their limits and gap at 1.5 diameters. Missing errors count at the cap and missing gap counts as zero. The two final features are worst utility and 25% nominal plus 25% average plus 50% worst utility.

## Referee and scoring

One choice must serve all four conditions. For each trial, `token` joins the motion summary. `accurate` records completion and numerical balance. `admissible` additionally enforces clearance, support, gear ratio and phase limits. `failed` lists the reasons. `delivery` is load work divided by positive drive work plus any net release of stored energy, with zero for inadmissible trials. Raw fractions can be present even for rejected motions.

A placement earns 75% mean and 25% worst delivery. For a duel take half the difference between the two scores, then add half a relative score. For the latter use the same 75/25 weights on the average of the four pairwise verdicts and the verdict between the two worst deliveries. A verdict is +1 for winning by more than 0.01, −1 for losing by more than 0.01 and zero otherwise. The other player earns the negative. Evaluate average delivery and four-condition success separately from this training payoff.

## Simulator and limits

- `nominal` uses the speed and load in the request. `near` reduces spacing by 0.19 Å, adds 0.71 Å axial offset and increases contact diameter by 0.5%. `far` applies the opposite offsets. Both use 1.35 times the load and 36 ps per pitch. `reverse` changes direction from rest at 36 ps per pitch.
- A full cycle covers the least common multiple of the tooth counts in pitches, with an extra half pitch to ramp from rest. Integration uses a 5 fs step. In `motions`, lengths are in Å, time in ps, forces in nN, torque in pN nm and energies in eV. Ratio is relative to ideal gearing. Phase is in teeth. The records summarize trajectories and omit individual time steps.
- This training set covers five gear pairs and only the five placements chosen by the frozen model per prompt. Some requests share identical motions, including with the earlier Drive Cycles training set. A motion can receive different grades under different support limits. For development, hold out entire gear pairs. Use separate geometries for final evaluation. The underlying v1 proposal model already saw these training prompts during short-run self-play.
- The simulation uses rigid bodies, a prescribed driver and an approximate contact force. A passing result does not demonstrate physical durability, fabrication or performance on unseen machines.

## Provenance

[Proposal model and recipe](provenance/proposals.json) · [Conditions](provenance/conditions.json) · [Motion checks](provenance/physics.json) · [Payoff](provenance/rule.json) · [Counts and results](provenance/summary.json) · [Source catalog](provenance/catalog.json) · [Upstream files](provenance/objects.csv) · [Machine parts license](provenance/Diamond_Machine_Parts.LICENSE)

The gear geometries derive from Tom Moore's Diamond Machine Parts. Review upstream terms before redistribution. The model outputs here are a small subset of the saved v1 self-play predictions.

| Input | SHA-256 |
| --- | --- |
| AtomPile Machines manifest | `{{MACHINES}}` |
| Motion schedule and solver build | `{{BUILD}}` |
