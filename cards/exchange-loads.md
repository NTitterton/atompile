# AtomPile Exchange Loads

**Public practice data, work in progress.** A designer can move a short chain of carbon atoms from one exposed edge of a gear to another. The mass must stay the same. Try to make a gear stiffer at two load locations while still letting every atom return when the load disappears.

[Methods and Python examples](https://github.com/NTitterton/atompile/blob/main/docs/flexible-exchange.md) · [Starting gears](provenance/flexible-exchange-parents.json) · [Fixed choices](provenance/flexible-exchange-plan.json) · [Scores](provenance/flexible-exchange.json)

Thirty distinct edits came from 36 nominations. Seven passed all four stiffness checks and all eight returns. Self-play found two successes in six attempts, as did supervision, the unmodified GPT-OSS checkpoint and the linear rule. Estimate and training with a uniform opponent each found one. The successful self-play edit on the first drawing returned even though its parent had changed shape. These are static tests on six familiar gears.

{{COUNTS}}

## Compare the proposals

```python
from datasets import load_dataset

votes = load_dataset("nicktitterton/atompile", "nominations", revision="exchange-loads",
                     split="test")
for vote in votes:
    if vote["method"] == "league":
        print(vote["id"], vote["nominations"], vote["move"], vote["trial"])
```

Each of six methods nominates one exchange on each of six drawings. The three learned strategies combine three GPT-OSS-120B seeds. The remaining three methods use the unmodified model or an engineering rule. Multiple methods can nominate the same exchange. Use `trial` to look up a unique child. Compare it to `id` followed by `.parent` in the trial table.

- The six `games` contain the legal pairs, carbon chain descriptors and original and reversed prompts from Open Exchange. The `decisions` contain both sets of submitted scores. Only the original order can nominate an edit. The linear control uses the included training coefficients.
- The `edits` table includes removal and restoration sites and the changes predicted by a carbon spring network. The first eight are for the original eight sectors, the last eight for shifted forces. Changes are in parts per million.
- The `rotors` and `trials` tables let the reader rebuild each capped rotor before relaxation. Mass in mDa includes both moving parts. Only the 16-tooth follower is in the flexible force test.
- The `readings` and `states` tables use the same row offsets and counts. For a successful series start at the unloaded structure, then apply ±500 and ±1,000 pN nm in each of two sectors independently. Follow each loaded state by another relaxation with the load removed.
- The state arrays contain positions in Å and internal AIREBO force components in eV/Å. Index atoms within a drawing. Equivalent row numbers need not refer to the same atom after a trade. If a loading run stops early, its available prefix appears separately in `edits.partial`. Each binary record holds six little-endian float64 values per atom, position first. The reader checks these records against the saved digests.

All four sector and amplitude measurements must improve stiffness by at least 0.2%. Every release must converge with no detected damage and restore the unloaded reference within 0.01 Å and 0.00001 eV. Keep stops in the denominator. The tests are static with a fixed hub. They cannot establish power transmission, warm operation or service life.

The six parent drawings occur in earlier sector, recovery and exchange studies. This supplement reuses their measurements. Keep all relatives of a drawing together when forming splits. A shared proposal counts once per method for the comparison and only once as a physical trial.

New data © 2026 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth and body edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
