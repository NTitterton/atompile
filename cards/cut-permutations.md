# AtomPile Cut Permutations

**Work in progress.** Which gear does a model choose when the same 16 options change places? Two teams of GPT-OSS-120B players saw the same 1,920 games in training. One always saw the same list of edits. The other saw a separate permutation of the edits and openings for each drawing.

[Study and reader](https://github.com/NTitterton/atompile/blob/main/docs/shuffled-cuts.md#play-a-shuffled-game) · [Rules](provenance/rules-shuffled-cuts.json) · [Decisions](provenance/shuffled-choices.json) · [Scores](provenance/shuffled-scores.json)

On 480 new shuffled lists the self-play team trained with shuffling gained 53 passing starts over the team trained in a fixed order. The mean work gain was +0.000834 with a 95% paired range from −0.001225 to +0.002874. Under reversal, the new team kept the same physical cut on 71 questions and the original team on five.

## Read the first shuffled question

```python
from datasets import load_dataset

questions = load_dataset(
    "nicktitterton/atompile", "questions", revision="cut-permutations",
    split="test", streaming=True,
)
row = next(q for q in questions if q["view"] == "shuffled")
print(row["id"], row["drawing"])
for marker, (cut, opening) in enumerate(zip(row["cuts"], row["openings"])):
    print(marker, divmod(cut, 4), opening)
```

Positions and physical indices start at zero. The first cut digit replaces X and the second replaces Y. The two players can choose different markers. The designer uses the cut on the left of @ and the inspector uses the opening on the right.

{{COUNTS}}

## Tables

* `questions` includes a plain instruction for each role, the GPT-OSS prompt and the markers. Practice has a standard list and a shuffled list. The test adds one more view that reverses only the cut half of the shuffled list. Join views by `id` and use a single prompt per decision.
* `games` contains one table of 16 physical cuts by 16 physical openings per drawing. Each cell sums eight credits in millionths. A start earns credit only if it passes all five loads. Divide a row sum by 128 million for the designer's score. Subtract its cell from the best cell in that column and divide by eight million for the inspector's regret.
* `moves` stores the physical choice and displayed position for every view, team and role. `readouts` has 32 binary32 digit scores per model and question view. Pair those records with the markers in the same view.
* `trials` holds all 7,680 completed test gears and a separate Uniform check. Each hexadecimal pass mask starts with bit zero at start zero. On starts that pass all five loads, energy triples give input, total brake work and uniform work in millionths of an eV.
* `rotors`, `cuts` and `starts` describe the hardware and launch conditions. `plans` contains provenance and the answer keys.

The training games overlap [Five Brakes](https://huggingface.co/datasets/nicktitterton/atompile/tree/five-brakes) exactly. Keep all views of a game and all of its possible completions together when splitting data. New test drawings exclude earlier rotations. Public answers make fresh drawings important for a new blind evaluation.

These are short, rigid simulations at fixed shaft spacing. Interpolation, integration limits, flexibility and mounting can all change the results. This comparison cannot establish that a design will work in fabricated hardware.

New data © 2027 Nick Titterton, CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). Tooth edits include new cut surfaces and added hydrogen. Keep the [original notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
