# AtomPile Five Brakes

**Work in progress.** A 16-tooth carbon gear has two editable sites. Choose one of four cuts at each. What will deliver useful work across five brake settings? A second player looks for an opening where changing those same cuts would help most.

[Study and Python examples](https://github.com/NTitterton/atompile/blob/main/docs/five-brake-design.md#try-a-two-cut-game) · [Rules](provenance/rules-five-brake-design.json) · [Player submissions](provenance/brake-players.json) · [Scores](provenance/brake-results.json) · [Contact trials](provenance/brake-finals.json)

The 480 random test questions have 7,680 distinct answers in physical coordinates. Across those wheels **552,146 of 983,040 starts** passed all five loads in the 20 fs screen. For a single choice per drawing, self-play scored 0.339223, supervision 0.337561 and a model of local tooth triples 0.341050.

On those same choices, requiring all five loads at [both finer simulation steps](https://github.com/NTitterton/atompile/blob/main/docs/fine-cuts.md#does-the-advantage-survive) reduced the self-play lead over supervision from 103 successful starts to nine. The paired 95% interval for the difference in work credit then included zero.

In a [separate design test](https://github.com/NTitterton/atompile/blob/main/docs/five-brake-design.md#did-either-finalist-beat-uniform) with direct contacts, the designer's first proposal kept 73 of 128 starts working at both finer settings. A search through the measured cuts kept 80. The unmodified reference kept 81. Both proposed wheels delivered slightly less uniform work per input on shared starts.

## Try a question

```python
from datasets import load_dataset

questions = load_dataset(
    "nicktitterton/atompile", "questions", revision="five-brakes",
    split="test", streaming=True,
)
row = next(iter(questions))
print(row["id"], row["drawing"], row["designer"])
```

Return a two-character string with the digit at X followed by the digit at Y. For the inspector use the `inspector` instruction and return an integer from 0 to 15. Both players see the drawing with both sites blank. The extra `prompt` and `markers` columns reproduce the format used to compare the next-token scores from GPT-OSS-120B.

{{COUNTS}}

## Choose a split

| Split | Drawings with blanks | Distinct completed wheels | Purpose |
| --- | ---: | ---: | --- |
| train | 1,920 | 30,720 | Train on the whole 16 × 16 payoff matrix |
| test | 480 | 7,680 | Compare policies on new drawings |
| repeat | 120 | 1,129 | Choose edits to the same repeating gear |

The train and test wheels stay separate even under rotation. Split whole questions, including all completions and starts. The transfer panel intentionally repeats the reference and each one-tooth change. Some transfer candidates have known histories. Report transfer separately. These public answers allow retrospective checks. For new prospective comparisons use fresh questions and lock decisions before running simulations.

## Measurements

The moving pair weighs 115,570.736 Da. Each distinct wheel faces 128 starts at each of five brake settings. The 25,298,560 launches in `trials` use interpolated contacts at a 20 fs step limit. Every launch was repeated on the same host. Both traversals count once. A start earns zero if any of its five launches fails. For surviving starts divide summed uniform work by summed charged input and cap at one.

* Use `games` for one matrix per question. Rows follow the cut strings from `00` through `33` in base four. Columns are openings in order. Divide an entry by 8,000,000 for mean credit over its eight starts. A designer earns the row average. An inspector earns the best score in the selected column minus the designer's score in that column.
* Join `trials` to completed words and `starts` to the zero-based start number. Masks follow increasing nominal torque in pN nm, from 650 to 1,200 in increments of 137.5. The least significant bit represents start zero. Energy triples give input, total work and uniform work in millionths of an eV, summed over the five settings on each surviving start.
* `readouts` holds 32 raw binary32 logits for the 16 pairs of digit scores for each model and drawing. `moves` gives the actions submitted before evaluating the two held-out panels. Divide the stored probabilities by one trillion. Deterministic controls have empty probability lists.
* `refinements` contains the shortlisted designs, the learned entry and the repeating gear at two step limits. `launches` gives the separate direct simulations at 5 fs and 1.25 fs. `reference` reuses earlier launches. `final` holds only new entries.
* Rebuild any candidate from `rotors` and `cuts`. The records in `plans` include the answer keys. Keep them out of blind requests.

A wheel can do well in the coarse screen and fail the direct check. The direct comparisons use rigid, simulated gears, fixed shaft spacing, a specified speed or torque motor and a short duty cycle. They do not establish durability, chemical stability or manufacturability.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
