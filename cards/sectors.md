# AtomPile Sectors

Which local edit would make a gear stiffer at the same mass? Choose one of six offered trades between two chains of carbon. An opponent chooses one of eight places to push. Each edit preserves carbon count, hydrogen count and the number of carbon bonds. All originate from the same H16 gear.

[Study](https://github.com/NTitterton/atompile/blob/main/docs/sectors.md) · [Protocol](provenance/sectors.json) · [Results](provenance/results.json) · [GPT-OSS adapters](https://huggingface.co/nicktitterton/nanollm/tree/sector-players)

{{COUNTS}}

## Read the first game

```python
from datasets import load_dataset

games = load_dataset("nicktitterton/atompile", "games",
                     revision="sectors", split="train", streaming=True)
r = next(iter(games))
print(r["prompt"])
print("A removes", r["options"][0]["remove"], "and restores", r["options"][0]["fill"])
print(r["passed"][0], r["score"][0])
```

Only pass the prompt or [observation](https://github.com/NTitterton/atompile/blob/main/src/atompile/sectors.py) to a player. The same row includes all the answers.

- `games` stores the actual carbon sites, chain features, prompts, stiffnesses for the parent and six options, six by eight pass matrix and expected scores. Carbon IDs are zero-based in the tooth-edited H16 stock. Each list of body cuts is relative to this stock. To restore sites, remove their IDs from the list of cuts. Append IDs for the newly removed carbon sites and rebuild hydrogen caps.
- `rotors` contains S8, intact H16 and tooth-edited H16 with bonds, coordinates in Å and provenance. Use the [reader](https://github.com/NTitterton/atompile/blob/main/src/atompile/sector_tables.py) to recover each complete structure. Sum masses over both gears and include the hydrogen atoms. `pair_mDa` uses thousandths of a dalton.
- `measurements` includes stiffnesses in spring-network units, hub and rim counts, bond counts and numerical checks. The first eight loads start at 0° and advance CCW by 45°. The next eight start at 22.5°. The spring constants are uncalibrated. There is no load in physical units here.
- `decisions` stores the unmodified base and all model decisions in both orders plus five control choices in the first order. The integer action is zero-based in prompt order. For designers `physical` restores the index into the original menu. For testers the same integer indexes a load.

## Scoring

A sector passes when the edited gear is at least 0.2% stiffer there. The designer gets half for passing at the sector selected by the tester and half for passing all eight. The tester gets the negative. The main deployment measure uses the exact average over eight equally likely tester actions. The independent [PettingZoo training game](https://github.com/NTitterton/atompile/blob/main/docs/sectors.md#play-one-training-game) needs no checkpoint.

On 440 evaluation menus, the mean score was 0.33622 for the base model, 0.46955 after supervision, 0.48622 with a uniform opponent and 0.48636 in self-play. Ridge regression on the same numerical observations scored 0.77884. It picked an edit that passed all eight sectors on 306 of 440 menus (69.5%). Self-play did so 528 times out of 1,320 (40.0%) across the three seeds. Moving the last three options to the front and reassigning letters left only 206 of those 1,320 physical choices unchanged. These are scores for a carbon spring model on related H16 drawings. They do not measure a physical torque capacity.

## Where these examples came from

There are 996 parents from elliptical opening searches for training. The 440 test parents come from six related site searches. The two splits share the tooth edits and most of the lattice. No complete parent or child drawing or full exchange is shared between them. Related test shapes are correlated and a few children repeat within a split. Keep each parent and its alternatives together. Use the original split for research comparisons.

We saw earlier whole-rim spring measurements and ran a small training pilot. We committed [all menus](https://github.com/NTitterton/atompile/blob/9c6b553b2d70d72b759ff4b4f54858f38242ed24/reports/sector-menus.json) before the full training measurements. The [fit](https://github.com/NTitterton/atompile/blob/0469632a06b27c12fabbf4fbe975f607be8d9c97/reports/sector-fit.json) and [test choices](https://github.com/NTitterton/atompile/blob/45eb300feea9e1c93c490083502765fea8dc92d3/reports/sector-choices.json) preceded the test response calculations. All scores are now public practice. These are linear static spring tests. There is no simulation of meshing, flexible drive under load, temperature or service life in this edition.

The atomic geometries derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The source files are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). We edited teeth, hollowed the body, exchanged carbon paths, rebuilt the hydrogen caps and simulated the elastic network. Retain the [original license](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
