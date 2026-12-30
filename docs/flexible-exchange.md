# Can the model make a flexible gear stronger without adding mass?

An [Open Exchange](open-exchange.md) player can take carbon from one exposed edge of a gear and fill a gap elsewhere. The teeth, mass and available material stay fixed. Training asks it to increase stiffness under eight separate pushes on the rim. The training environment treats the carbon bonds as springs. **Would the same edit help if every hydrogen and every carbon outside the hub could move?**

Here we let six methods choose one exchange each on the six previously tested [flexible gears](sector-flex.md#which-shapes-and-loads). We know the original gears’ responses and have seen the earlier menus of six edits. The new options exclude all of those edits. Keep the same supports, two contact sectors and signed loads on each parent and child.

| Starting drawing | Contact sectors | Legal choices | Mass of both gears, Da | Did the original return after all eight loads? |
| --- | --- | ---: | ---: | --- |
| fixed.240317.0420 | 0 and 4 | 285 | 122,103.554 | No |
| fixed.240318.0348 | 1 and 5 | 372 | 122,698.226 | Yes |
| fixed.240319.0488 | 2 and 6 | 192 | 121,789.252 | Yes |
| updated.240317.0412 | 3 and 7 | 242 | 122,404.084 | Yes |
| updated.240318.0134 | 0 and 4 | 185 | 122,383.924 | Yes |
| updated.240319.0164 | 1 and 5 | 327 | 122,203.419 | Yes |

The [parent record](../reports/flexible-exchange-parents.json) identifies each drawing, the number of options and the sectors. The measured part is the H16 follower. The mass includes the unmodified S8 driver. Every allowed trade must keep the carbon and hydrogen counts and the number of carbon bonds, pass the geometry checks and have an exact inverse. Rebuild the selected wheels and compare every support site, loaded site and applied force vector against the earlier fixture.

## Who gets to choose?

Use the original presentation of the chain inventory. Keep the first maximum in physical order for the base model and both engineering rules. **Estimate** adds the predicted effects at the two ends, holding the original displacement field fixed. **Linear** fits the training scores from the rounded chain features. Both decisions precede measurement of the revised gear.

For each trained strategy, three seeds gave us three individual designers. Give each designer one vote. Prefer the move with the most votes. When all three disagree, sum their scores for each of those three moves and take the largest. Break any remaining tie by physical order. This always returns one of the three actual proposals. The [voting rule](../src/atompile/flexible_exchange.py) uses no child outcomes and has no access to the two test sectors. Keep the individual choices in the record.

The three strategies are supervised training, further training against a uniform opponent and self-play. Count each of the six starting drawings once per method, even when several methods submit the same decision. Calculate the response of a shared choice only once per traversal.

## What counts as a successful change?

The [primary comparison](../configs/flexible-exchange.json) is the number of successful self-play choices minus the number of successful Estimate choices. Keep all six cases. Report every decision, including results on the five parents that returned and on the one that changed shape.

1. Relax the proposed gear at zero applied force using AIREBO with the original hub carbons fixed. Start eight independent pushes from this zero, applying ±500 and ±1,000 pN nm in each sector separately.
2. Use the [slope between opposite signs](sector-flex.md#what-is-stiffness-when-the-rim-can-bend) at each magnitude. All four measured stiffnesses must improve by at least **0.2%** over the parent at the same sector and load.
3. Release each push and relax again. In all eight cases [every site must return](rim-recovery.md#what-would-count-as-returning) within 0.01 Å of its own initial zero, and the internal energy within 0.00001 eV. A child can repair a parent that failed to return.
4. Require convergence, force and contact checks throughout. Repeat each calculation on the Spark. Keep any failure, including a solver stop, in the denominator.

Count successes in the spring model separately, first on the same two sectors and then on all eight. Report the extra half-sector rotation as a separate check. The original Open Exchange comparison across 440 drawings retains its own score. This is a small static transfer test. It cannot establish performance in moving contact, durability or thermal stability.

## Recreate the selection

From a checkout with the [simulation dependencies](../AGENTS.md#checks), verify the six parent geometries. The second step requires the GPT-OSS [Open Exchange proposals](open-exchange.md). It reads both sets of submitted scores to check their integrity, then uses only the original presentation for selection. Supply `--record` instead of `--verify` when building a fresh report.

```sh
job=scripts/workshop/flexible_exchange.py
python "$job" parents --verify
selection=$(sha256sum reports/flexible-exchange-parents.json | cut -d' ' -f1)
choices=$(sha256sum reports/exchange-choices.json | cut -d' ' -f1)
python "$job" nominate --selection "$selection" --choices "$choices" --verify
```

## Reproduce the load and return tests

Use the [same serial LAMMPS build](bevel-flex.md#reproduce-the-comparison) with `NANOLLM_LMP` pointing at the binary and `NANOLLM_CH` at its `CH.airebo` file. Supply the matching shared library as `LIB`. Use an empty, private working directory `WORK`. The six starting drawings, old returns and fresh choices must be present before the first new measurement.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runner=scripts/workshop/measure_exchange.py
plan=$(sha256sum reports/flexible-exchange-plan.json | cut -d' ' -f1)
set -- --plan "$plan" --library "$LIB" --root "$WORK/flexible-exchange"
python "$runner" measure "$@" --workers 2
python "$runner" repeat "$@" --workers 2
```

Each independent run writes up to 17 sets of atomic positions and internal forces per drawing. A worker can resume at a completed drawing. To parallelize across processes use disjoint `--start` and `--end` intervals of distinct drawings, with the upper bound excluded. Retain the same simulator and host for an exact repeat. Keep failed solves in the record with their available files.

For the full check supply the raw equilibria from [Open Exchange](open-exchange.md). Use `pack` before `verify` when generating a fresh report. Each pass matches the two runs, recovers every force in the original atom order, checks contacts and compares each drawing with the spring estimate for that same edit.

```sh
spring=$(sha256sum reports/exchange-test.json | cut -d' ' -f1)
python "$runner" verify "$@" --exchange "$spring" --exchange-root "$WORK/open-exchange"
python "$runner" check --plan "$plan" --exchange "$spring"
```

The shorter `check` command recalculates the grades from the compressed measurements without rerunning LAMMPS. It still verifies the choice records. The public measurements contain hashes of the full states, force audit results, energy, displacement and contact summaries. Regenerate the positions and forces with the first two commands.

## Read a gear before and after an edit

Get the [public exchange-loads tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/exchange-loads) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py exchange-loads
```

Use the [standalone reader](../src/atompile/exchange_loads.py) to redo the decisions on CPU. The six inputs are a subset of the Open Exchange test split. The tables include both orders of each prompt and every player’s scores. The original order determines these nominations.

```python
from atompile import exchange_loads as x

db = x.evidence()
gears, votes = x.recover(db)
result = x.grade(db)
print(result["primary"])
for v in votes:
    if v["method"] == "league":
        grade = result["drawings"][v["trial"]]
        print(v["id"], v["nominations"], v["move"], grade["status"],
              grade["min_gain_ppm"], grade["returned"])
```

One `games/test` row gives a gear and its legal exchanges. The `decisions/test` row contains individual scores. Joining `nominations/test` to `edits/test` on `trial` gives the removed and restored carbon sites, plus the predicted stiffness change in parts per million at the sixteen spring positions. The predictions are measured in the spring model. GPT-OSS chooses the sites.

The `trials/direct` rows include each unchanged parent and each distinct nominated child. A parent’s ID is the game ID followed by `.parent`. A child’s ID is its `trial` value. The two numeric columns `offset` and `saved` give the relevant slice in each of `readings/direct` and `states/direct`. The number of shared drawings need not be the same for all methods.

```python
from atompile import exchange_loads as x

db = x.evidence()
stock = x.menus.Stock.read(db)
trials = {row["id"]: row for row in x.trials(db)}
_, votes = x.recover(db)
v = next(v for v in votes if v["method"] == "league")
for key in (v["id"] + ".parent", v["trial"]):
    trial = trials[key]
    print(key, trial["pair_mDa"] / 1000, trial["failure"])
    for point in x.points(db, trial, stock=stock):
        row = point.record
        print(row["step"], row["start"], row["energy_eV"], point.data.shape)
```

Each row of `point.data` gives one atom’s position in Å followed by the three internal force components in eV/Å. The array follows the finished rotor’s own atom order. The edit changes the hydrogen caps, so indices in two different arrays need not refer to the same atom. Use `point.ase()` with the optional ASE dependency for a snapshot including the separately applied field. A failed release has no final atom array. If loading stopped early, `partial_states(trial, edit)` yields the available arrays by step. Those partial states have no stiffness or return verdict.

Group by starting drawing and earlier search history before any split. These parents also appear in [Rim Responses](rim-recovery.md). Using one method’s measurements as training labels can reveal a second method’s outcome when both nominated the same edit.

For a new export set `STATES` to the directory containing `sector-loaded`, `release-rim` and `flexible-exchange` from the three measurement runs. Building needs the original force arrays. The audit works from the complete archive in the research checkout.

```sh
script=scripts/workshop/pack_exchange_loads.py
python "$script" build --root "$STATES"
folder=artifacts/experiments/exchange-loads
python "$script" audit --folder "$folder" --verify \
    --sha256 "$(sha256sum "$folder/manifest.json" | cut -d' ' -f1)"
```

Omit `--verify` to generate the first audit in a new checkout.

## Six starting gears and thirty edits

The [published selections](../reports/flexible-exchange-plan.json) cover all six methods on each gear. Of the 36 submissions, 30 give distinct edited gears. In three of the six cases self-play and the uniform opponent proposed the same trade. On `fixed.240319.0488` all three trained designer families proposed the same change. Count each agreement in the per-method totals and once in the number of physical tests.

The three self-play seeds agreed unanimously on one gear. On three gears two seeds picked the same change. On the remaining two, the summed scores broke the tie. Those decisions use only the original list. The [order check](open-exchange.md#does-the-order-of-choices-matter) applies separately to the complete spring test.

## Which changes survived the flexible test?

**Seven of 30 distinct edits passed.** The self-play designers found two successes in six attempts. Estimate found one. The unmodified GPT-OSS checkpoint, supervised designers and linear rule each found two. These six familiar drawings give us individual cases to inspect. We have no evidence here of a general self-play advantage.

| Method | Spring model, both tested sectors | Spring model, all eight | Flexible, all four stiffness checks | All eight releases returned | Passed both flexible requirements |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified GPT-OSS | 0 | 0 | 2 | 5 | 2 |
| Supervised | 0 | 0 | 2 | 6 | 2 |
| Uniform opponent | 0 | 0 | 1 | 4 | 1 |
| Self-play | 0 | 0 | 2 | 5 | 2 |
| Estimate | 5 | 4 | 1 | 4 | 1 |
| Linear | 4 | 4 | 2 | 6 | 2 |

On the first drawing the parent changed shape on release. The self-play proposal `0-0213` returned on all eight attempts. Its smallest measured stiffness increase was **2.41%**. Supervision proposed a different successful edit. The second self-play success, `2-0136`, had a minimum stiffness increase of **4.99%** (rounded). All three trained methods chose that same edit. On the fifth drawing the engineering rules agreed on `4-0021`, which passed where every GPT-OSS submission missed. Among the five parents that returned to start, self-play and Estimate each succeeded once.

The two tests often disagreed. Of eight distinct edits that passed the spring screen on the two measured sectors, just two passed the flexible test. Five others passed the flexible test after missing that screen. These counts describe a deliberately selected set of proposals. One base-model edit had an unresolved loaded state. We kept it as a failure. Static AIREBO tests with the hub fixed leave sustained motion and operation in a transmission untested.

See [every method and drawing](../reports/flexible-exchange.json) and the [repeated measurement records](../reports/flexible-exchange.json.gz). The trials were measured and repeated on the same Spark.
