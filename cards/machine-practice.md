# AtomPile Machine Practice

Choose one of six alternatives in a simulated mechanical design problem. Can you find a lighter gear that bends and recovers? Which brake can a given pair drive? Can you predict the first reason a start fails?

[Seven events](https://github.com/NTitterton/atompile/blob/main/docs/machine-practice.md) · [Enter without looking at results](https://github.com/NTitterton/atompile/blob/main/examples/benchmark/README.md) · [Grade on CPU](https://github.com/NTitterton/atompile/blob/main/docs/practice-tables.md)

{{COUNTS}}

## Ask a question

```python
from datasets import load_dataset
questions = load_dataset("nicktitterton/atompile", "questions",
                         revision="machine-practice", split="original", streaming=True)
q = next(iter(questions))
assert set(q) == {"event","id","prompt","view"}
print(q["prompt"])
```

The default configuration contains only the prompts and their identifying fields. Give a player one prompt per decision. Record a letter A–F. For launch forecasts you can supply the probability of passing too. Stay in the designer role. Use no simulator, extra examples or feedback. Answer all 384 original questions before using the second order.

## Score after submitting

The 288 reordered questions shift the same six physical choices by three positions. They form a paired check on stability. There is no second order for the 96 launch forecasts. Keep both views together when splitting. Every label is public. These are practice cases on related gears, with overlap with earlier evaluations and training studies. Reserve new machines for independent testing.

- `answers` lists all optimal letters and the full scorer input in `item_json`.
- `options` has six rows per original question, including rejected options. Read `floor_pN_nm` as guaranteed mean brake torque, `mass_Da` as the total moving mass and `diameter_A` as the swept follower diameter in ångströms. A missing reading is null. Use `qualified` to distinguish an eligible design from a correct “none”.
- `decisions` has one shard per player per order. There are 29 players, including 27 adapters of GPT-OSS-120B, unadapted GPT-OSS and Inkling-2-Mini-Base. Each vector contains scores for six letters. There are 19,488 decisions. The same data produced the [paired model comparison](https://github.com/NTitterton/atompile/blob/main/docs/machine-practice.md#compare-on-the-same-problems).

On the first presentation Sectors self-play averaged 0.488 on Exchange against 0.333 for unmodified GPT-OSS and 0.780 for a simple estimate. When the rows moved, its lead over supervision fell from 0.053 to 0.003. The 96 forecast questions include 24 failed launches. Inkling predicted a pass on all 96 and every GPT-OSS player predicted a failure on all 96. Their pass/fail balanced accuracy was 50%. Compare each event separately and check both orders.

These are simulation and spring calculations. Linear spring calculations, rigid dynamics and flexible tests measure different requirements. Retain event denominators, failed starts, ties and unresolved tests. A score from a single event does not measure general machine design skill.

## Credits

The machine drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Retain the [license](provenance/Diamond_Machine_Parts.LICENSE), [catalog](provenance/catalog.json) and [source inventory](provenance/objects.csv). Original S8 and H16 SHA-256 digests are `{{S8}}` and `{{H16}}` respectively. Model choices are released without weights. New questions and simulation data are CC BY 4.0, © 2026 Nick Titterton.
