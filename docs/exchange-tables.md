# Play a carbon exchange from the tables

Use these tables to reproduce [Open Exchange](open-exchange.md). Each player makes one decision. The designer combines two surface changes. The tester attacks one of eight parts of the gear. The [reader](../src/atompile/exchange_tables.py) can settle every legal match on CPU using stored measurements.

## Which carbon sites can I trade?

The `games` table contains the starting gear, both prompt orders and the list of legal moves. Each move is one row in `pairs`. The two integers index `chains`, first a cut then a fill. Both indices start at zero. The chain lists the site numbers in the reference gear, sign (−1 for a cut, +1 for a fill), angle in degrees, radius and height in tenths of an ångström, and a magnitude estimated from the parent displacement in parts per million. The model sees rounded and binned values in the [prompt](open-exchange.md#what-does-the-model-see).

Give a model just the prompt. Give its decoder the allowed pairs. Keep the body, all measurements, and the other players’ scores out of the model input. The stock comes from the same lattice as [Sectors](sectors.md). These are new evaluation exchanges on **known parents**. The study excludes earlier test actions and related training edits in both directions. These are public practice data.

## Play on CPU

Get the [public open-exchange tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/open-exchange) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py open-exchange
# For live model inference only
python scripts/download_experiments.py exchange-players
export PLAYERS=artifacts/experiments/exchange-players
export MODEL=b62bb3cf40c0666178283ed677feb28e21d704278861824b59d80961ec936a65
```

Use the checkout with its Python dependencies. Supply the local folder with `manifest.json` and its trusted SHA-256. Only `games/train` and `measurements/train` are required for this example. Zero ratings choose the first legal move. A policy can supply one real number per chain instead.

```python
import numpy as np
from atompile import exchange_tables as exchange

def one_turn(folder, sha256):
    game = next(exchange.training(folder, sha256=sha256))
    prompt, pairs = game.request()
    print(prompt)
    ratings = np.zeros(int(pairs.max()) + 1)
    move = game.select(ratings)
    sector = 3
    print(game.play(move, sector))
    return game.play(move, sector, shifted=True)
```

- `request("reverse")` reverses the list and adjusts **both** indices in each pair. The order of the pairs themselves stays fixed. Use `select(ratings, "reverse")` for scores in that order.
- `play(move, sector)` gives the site numbers, eight signed stiffness changes in ppm, the worst bounded score, the two opposite rewards, and flags for failure and passing the 0.2% threshold everywhere. `shifted=True` retests a fixed move with all loads rotated 22.5°.
- The archived `gains_ppm` matrix has one row per pair. The first eight columns give the original directions. The rest give the shifted directions. A failed calculation has −1,000,001 in every column. A failed trade earns −1. A gear with no legal move has no readings and no prompt. The two tables keep its row for the denominator.

## Rebuild the atoms

Use `rotors/geometry` and `games/train` alone. The driver and both H16 references include actual coordinates and bonds. The `body_carbons` field is a list of **absent** carbon sites in the tooth-edited reference. A cut adds sites to that list and a fill removes sites. The reconstruction replaces the affected hydrogen caps and checks composition, carbon bond count and total mass. The returned positions are drawings before relaxation.

```python
from atompile import exchange_tables as exchange

def rebuild_one(folder, sha256):
    db = exchange.evidence(folder, sha256=sha256)
    stock = exchange.Stock.read(db)
    row = next(r for r in exchange.games(db, "train") if r["moves"])
    before = stock.rebuild(row).part
    after = stock.rebuild(row, 0).part
    print(row["id"], row["pair_mDa"] / 1000, "Da")
    return before.atoms.xyz, after.atoms.xyz, after.bonds
```

## Which decisions can I reproduce?

There are 996 training drawings and 440 evaluation drawings. For each drawing `screen` has one character per potential trade in physical order. `+` marks a legal pair. See the [key](../src/atompile/open_exchange.py) for exclusions and the [enumeration](../src/nanollm/workshop/chain_pairs.py) for the original candidates. The game stores only chains used in at least one legal pair.

Each nonempty evaluation entry in `decisions/test` contains 30 submissions. The four controls have no model scores. Each of two orders has ten designers and three testers. Designer scores give A minus B at each chain in that order. The base appends its eight tester logits. Each tester stores its own eight logits. To grade an attack, subtract the base logits in the same presentation and recover the distribution over sectors. The action field is always a zero-based **physical pair** or sector index.

Use `exchange.grade(db)` with the three test tables and `coefficients/train`. This checks every submitted index against the scores and refits no model. The release audit also uses the training gains to recalculate the 18-variable linear control, recovers each binary measurement record, rebuilds the first and last available trades on each drawing, and checks the geometry of all deterministic test decisions and the two hindsight winners.

## Build an archive

Use the two verified sets of load sweeps and the matching public reports. Keep the raw sweeps for the build. The audit needs only the resulting package and source checkout.

```sh
python scripts/workshop/pack_exchange.py build --root runs/open-exchange
python scripts/workshop/pack_exchange.py audit --sha256 "$MANIFEST"
python scripts/workshop/pack_exchange.py audit --sha256 "$MANIFEST" --verify
```

Use the digest printed by the first command for `MANIFEST`. A complete grade still describes linear static springs on an isolated gear. Test an atomistic model and the actual drive separately.
