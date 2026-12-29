# From a prompt to an edit

[Edit Ranking](edit-ranking.md) uses three presentations of the same carbon exchanges. The original six-way question displays letters. Each of the other players reads a sequence of six individual requests, with or without a pair of counts. Get the [tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/edit-ranking) and [adapters](https://huggingface.co/nicktitterton/nanollm/tree/ranking-players) from the public research branches. The [original comparison](edit-ranking.md#did-the-gears-improve) includes all 335 test bodies.

```sh
python scripts/download_experiments.py edit-ranking ranking-players
export PLAYERS=artifacts/experiments/ranking-players
export MODEL_SHA=8b51d6bb95cba5f35d692442bcfab0d226dfaa18fccb5f2113bf6000236d1bfe
export ROOT=artifacts/experiments/edit-ranking
export DATA=2ebaf0fdbe42c85c1699ca1e1fe93c1b503caaf86bca73758979df4fca94c6f1
```

For an [original six-way model](sectors.md#what-goes-in-a-checkpoint), also get `sector-players`. Replaying the archived actions from the dataset needs no model files. The [Spark replay](../reports/ranking-players-replay.json) checked all 13,065 decisions and 239,860 raw model scores across the three presentations. Six additional rules per body bring the total to 15,075 decisions.

## Which index refers to which edit?

Every game lists six `options` in the original order A through F. Entry `j` in `plain` or `ranked` asks about option `order[j]`. Mapping back matters whenever we ask which gear would result from a prediction. A tester digit refers to a sector, so the permutation never changes it.

The [reader](../src/atompile/ranking_archive.py) pairs each prompt with its original index. This example uses only a local manifest, the small stock table and training games. Use the matching manifest SHA-256 from the release receipt.

```python
import os
from pathlib import Path

from atompile import ranking_archive as rank

def inspect_one(directory, sha256):
    db = rank.evidence(directory, sha256=sha256)
    stock = rank.Stock.read(db)
    row = next(rank.games(db, "train"))
    text, option = rank.prompts(row, "ranked")[0]
    letter = "ABCDEF"[option]
    print(text)
    print(letter, row["passed"][option], row["score"][option])
    print(row["options"][option]["carbon_sha256"])
    return stock.rebuild(row, letter).part

part = inspect_one(Path(os.environ["ROOT"]), os.environ["DATA"])
print(len(part.atoms), len(part.bonds))
```

Each parent is a sorted set of missing carbon sites in the tooth-edited reference. A proposed cut adds indices to that set, a fill removes them. After applying both changes, reconstruct terminal hydrogens, bonds and the cap map in the drawing’s own order. The stock reader checks the carbon identity, carbon and hydrogen counts, carbon bond count and pair mass.

## Which data are new?

| Table | Training | Evaluation | Contents |
| --- | ---: | ---: | --- |
| `games` | 996 | 335 | Six moves, each prompt, canonical order, original and shifted responses, pass bits and scores |
| `measurements` | 6,972 | 2,345 | Parent followed by A–F. Each drawing has 16 spring readings and numerical checks. |
| `coefficients` | 2 | 0 | Fitted controls with 26 and 34 terms |
| `decisions` | 0 | 15,075 | Thirteen players per presentation and six numerical controls for each parent |

The geometry split also holds three reference rotors. Training drawings and responses are the [Sectors training split](sectors.md), with two new ways of asking the question. Do not count those spring measurements twice. The 335 evaluation parents come from the [lighter search](lighter-gears.md). Each has six new exchanges. Excluding the same final drawing leaves shared atoms, parentage, proposal histories and some repeated edit descriptions.

## What does a prediction contain?

For each model, store the raw next-token logits in a flat float32 list. The [role reader](../src/atompile/ranking_choices.py) recovers the shapes below. Each row of a single-edit prediction corresponds to one canonical prompt. There are 239,860 scores in total. Rule rows have no logits.

| Player | Original | Plain or ranked |
| --- | --- | --- |
| Unmodified | A–F and 0–7 | Six rows of A, B and 0–7 |
| Designer | A–F | Six rows of A and B |
| Tester | 0–7 | Six rows of 0–7 |

The `physical` field in a decision always gives the zero-based original option or sector. A designer or rule also identifies the carbon drawing. [Recompute every action](../src/atompile/ranking_archive.py) from the raw scores, including the subtraction of the frozen tester scores. With all tables available, `rank.grade(db)` reproduces the comparisons across two sector alignments and three stiffness thresholds on CPU. Reconstructing positions and hydrogens takes only the stock and selected game. Neither operation repeats a spring solve.

In an evaluation, show the player only the corresponding text. The tables include the answers, the numerical tests and the decisions. A descriptive replay using published labels cannot establish performance on an unseen geometry family.
