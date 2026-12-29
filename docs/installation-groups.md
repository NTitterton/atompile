# Keep repeated measurements together

The same S8–H16 transmission can appear under two different letters. A second study can measure it again at a smaller step. A third study can copy some of the first study’s scores and add new tooth shapes. A random split of the rows can put the very same installation on both sides of a model evaluation.

The [installation reader](../src/atompile/installations.py) creates one **training row per installation, physical machine, maximum step and duration**. All eight starts stay in the row. Every mounting, alternative tooth cut and numerical repeat for that installation gets the same validation fold.

## Build a small training set

[Install AtomPile](data.md#install-just-the-reader) with the Hub extra for the first download. No simulator, GPU, model or authentication is needed.

```sh
atompile installations --download --limit-mb 2 --parquet runs/gear-training.parquet
```

This reads `games/train` and `games/resolution` from [Shims](shims.md). A fresh download on the Spark stored **936,564 bytes** including metadata. The exported file was 411,448 bytes. Size can vary with the Parquet writer. Omit `--download` for local use and omit `--parquet` to just inspect the counts.

| Quantity | Shims |
| --- | ---: |
| Installations | 1,536 |
| Game rows, including the 128 repeats | 1,664 |
| Actions across those games | 9,984 |
| Actions that duplicate another in the same game | 75 |
| Distinct pairs of installation and machine | 9,147 |
| Exported rows, including the 762 finer measurements | 9,909 |
| Physical starts represented | 79,272 |

**One example of the count.** If both observed errors round to zero, Shims A and D specify the same mounting. Both names remain in `origins`, but there is just one result for each start. If a finer run fails a start that passed originally, the export keeps both measurements and puts them in the same fold.

### Include another edition

The optional flags require the corresponding public edition in the installed table guide. The default input remains Shims.

| Option | Input | Handling |
| --- | --- | --- |
| `--repeats` | [Mounting Repeats](mounting-repeats.md) | Verify both earlier panels against Shims. Keep the 2.5 and 1.25 fs repeats and both 48-pitch runs separately. |
| `--rebuild` | [Rebuild](rebuild.md) | Check the draft, A and B against Shims E, A and D on the original installation. Append the new alternatives. |

The reader refuses a disagreement on a shared result. It compares **the full installation**, both row masks, nominal span and axial offset, follower register, maximum step and number of pitches. The test for identity uses exact values. Close but distinct mountings can have different outcomes.

`--limit-mb` bounds the combined selection in decimal megabytes before downloading. Every edition has its own manifest. Keep the notices and original licenses with distributed derivatives. See [the release record](../RELEASE.md).

### Combine Shims and the four new repeat panels

```sh
atompile installations --download --repeats --limit-mb 2 --parquet runs/gear-repeats.parquet
```

A fresh anonymous download of these training inputs on the Spark took **1,688,944 bytes** including metadata. The two editions describe 13,824 actions. The reader identified 111 duplicate letters within games and 1,524 settings already present in the earlier edition. This gives **12,189 measured settings and 97,512 physical starts**. The 1,536 installations and 9,147 pairs of site and machine stayed the same. Adding 18,240 new trajectories brought more evidence about the simulator, with no extra independent sites.

The three short repeats each have 762 distinct settings at 5, 2.5 and 1.25 fs. Each longer repeat has 378 at 5 or 1.25 fs. The optional identity check found no shared site with the 256 Shims test installations. The [repeat comparison](mounting-repeats.md#what-changed-at-a-smaller-step) measures changes in specific outcomes and decisions.

### Add the second attempt

```sh
atompile installations --download --repeats --rebuild --limit-mb 3 --parquet runs/gear-repair.parquet
```

The three training downloads took **2,608,187 bytes** on the Spark. The reader checked all 9,856 Rebuild actions. It merged 21 duplicate choices and matched 4,203 settings to Shims. Rebuild adds 5,632 distinct settings, each measured on eight starts.

| All three editions | Count |
| --- | ---: |
| Actions in the source games | 23,680 |
| Distinct pairs of installation and machine | 14,779 |
| Measured settings | 17,821 |
| Starts across those settings | 142,568 |
| Distinct installations | 1,536 |

The [overlap report](../reports/installation-groups.json) also includes a separate check against the 256 Shims and 384 Rebuild test sites. No exact match crossed these three groups. The example command leaves test data on the Hub. Add `--check-tests` and allow a larger download to reproduce that check.

## Split by site

For example, hold out fold 0 and fit on the other four. With Shims alone this holds out 273 sites and 1,725 rows. The other four folds have 318, 326, 301 and 318 sites.

```python
import json
import pyarrow.compute as pc
import pyarrow.parquet as pq

table = pq.ParquetFile("runs/gear-training.parquet").read(use_threads=False)
info = json.loads(table.schema.metadata[b"atompile"])
training = table.filter(pc.not_equal(table["fold"], 0))
validation = table.filter(pc.equal(table["fold"], 0))

left = set(training["site_key"].to_pylist())
right = set(validation["site_key"].to_pylist())
assert left.isdisjoint(right)
assert len(left | right) == info["sites"]
print(info["start_order"])
```

The five folds are a convenience for validation within the training pool. They stay fixed when adding editions. Public Shims models already saw the original training rows. A new split cannot remove those exposures from a trained model. For a prospective comparison, freeze the methods before scoring fresh installations.

### What to use as inputs and labels

| Column | Use |
| --- | --- |
| `installation` | Normalized coordinates. See the [physical units and ranges](../configs/rivals.json). |
| `machine` | S8 and H16 masks, nominal spacing and axial offset in Å, and follower register in teeth. The simulator applies the installation errors separately. |
| `maximum_step_fs`, `pitches` | Requested integration limit in fs and run duration in nominal pitches. Integer step counts can make the actual step smaller. |
| `passed` | Eight binary targets in the order saved in `start_order`. Each drive covers forward and reverse motion, first moving and then starting from rest. |
| `score` | Half the fraction passing plus 0.5 for passing everything. |
| `work_credit` | The original tie breaker. For each of the four starts, multiply the two drives’ credit values, then average the four products. Use the original measurement tables for energies in eV. |
| `site_key`, `shims_id`, `fold` | Grouping and traceability. Keep these out of model inputs. |
| `weight` | Each installation contributes total weight one. Divide equally over its distinct machines and then equally over that machine’s measured settings. Recompute after subsetting if equal site weight matters. |
| `origins` | All contributing edition, split, game ID, move and physical candidate records. Use the stored IDs because Rebuild renumbers training sites. |

For a forward model, use installation, machine and integration settings to predict the outcomes. For a design policy, use the original game observations and allowed actions. The table contains results from alternatives a designer has yet to try. Including those results in the observation would give away the answer.

### Check for test overlap

```sh
atompile installations --download --check-tests --json
```

This optional check also downloads the relevant `games/test` files. Only the ID, stage and installation columns enter the check. It verifies that repeated panels refer to the same sites and checks for exact overlap with training and any earlier test panel. No test rows enter the export. All 256 Shims test sites passed this check.

The key hashes the literal bytes `b"S8-H16/rivals-v1\0"` followed by `struct.pack("<B5d", start, span, axial, load, pitch, diameter)` in Python. Normalize signed zeros to positive zero. The first four bytes of the SHA-256 digest, interpreted as a big-endian unsigned integer modulo five, give the fold. This groups exact installations within these experiments. It does not establish independence of similar designs, rare operating conditions or nearby points.
