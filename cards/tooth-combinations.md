# AtomPile Tooth Combinations

Try one change at a time on a 16-tooth gear. Can the best individual changes work together? A player gets the results of **49 drawings** at an installation. It proposes one complete gear. A tester chooses one of eight signed output loads, without seeing the new gear. The two GPT-OSS prompt variants differ in how the model names each cut.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/tooth-combinations.md) · [Table reader and CPU game](https://github.com/NTitterton/atompile/blob/main/docs/combination-tables.md) · [Proposals and controls](provenance/results.json) · [Adapters](https://huggingface.co/nicktitterton/nanollm/tree/combination-players)

{{COUNTS}}

## What an agent sees

```python
from datasets import load_dataset

items = load_dataset("nicktitterton/atompile", "games", revision="tooth-combinations",
                     split="train", streaming=True)
first = next(iter(items))
print(first["draft"], first["loads"])
print(first["costs"][0])
print(first["ranked"])
```

The first row of `costs` belongs to the draft. Then come three alternatives at each of the 16 teeth in order, skipping the unchanged cut. Each row contains eight sums of squared input torque error in units of (0.001 pN nm)². Positive and negative loads alternate. Divide the sums by 256 times `phases` and by a million to recover mean squared error in (pN nm)². The prompts compress the measurements to ordered digits, binned gaps, costs on the draft and individual worst-load choices. Use the same information for each designer.

In the `physical` prompt a digit gives the cut ID. In the `ranked` prompt a digit gives its zero-based position when sorted by mean single-edit cost on that tooth. Ties prefer the lower physical digit. Reorder the four logits into physical order **before** taking the first maximum. Each complete gear has the same mass and diameter. The score describes a stationary torque curve, without acceleration or elastic deformation.

**Public practice release, work in progress.** All nine trained ranked designers reproduced the Independent rule on all 480 new requests. The primary difference in worst-load cost between ranked self-play and Independent was exactly zero. Unadapted GPT-OSS-120B answering with physical cut indices achieved 32,545.98 (pN nm)², the lowest average among submitted methods when pooling the three seeds per training method. One seed trained against a uniform opponent reached 32,506.10. The 32 installations are related, with 15 torque bands apiece. These measurements test static torque error within one family of gear drawings.

## What the simulator sees

- `rotors`, `edits` and `layouts` reconstruct the S8 and H16 gears. `excluded` lists all base-4 codes that breach the lateral center constraint. The charge for an excluded drawing is 6,000² per angle in (pN nm)² in addition to the angle losses.
- `panels` holds the torque readings for the active local combinations at each angle. The training panel has one phase of 256 samples. The test panel interleaves two phases into 512 samples. Use the reader to reconstruct any of the 4,294,967,296 possible words, applying the same failure and clipping rules. An agent must commit to a design before inspecting these tables on test cases.
- `targets/train` contains minimum mean-cost balanced training words. `decisions` holds the original scores of each policy under each prompt. Keep the two layouts separate. Match on request ID. `outcomes/test` stores the scores of all 27 entries plus the minimum mean-cost drawing. It records each interaction with overlapping edits, failed angles and balance penalties.

**Splitting.** The 1,024 training games reuse [Whole Pattern](https://huggingface.co/datasets/nicktitterton/atompile/tree/whole-pattern) training costs and targets. The 480 evaluation games cover four new shaft displacements, eight registers and fifteen overlapping load bands. Keep these bands and both phases together. The related machines share atoms and a rigid force law. Use the test tables, decisions and published optimum for analysis. Reserve new displacements and gear families for prospective evaluation.

## Source and limits

These are simulations derived from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The [upstream license](provenance/Diamond_Machine_Parts.LICENSE) and credits travel with the data. We used `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We changed the tooth cuts and body, added hydrogen at cut bonds and calculated responses. See the [catalog](provenance/catalog.json) and [object list](provenance/objects.csv). The test checks a numerical drawing under a specified contact approximation. It does not establish stability, manufacturing feasibility or the efficiency of a moving gear.
