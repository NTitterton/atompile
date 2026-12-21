# What can the hydrogen forces teach us about a gear contact?

The [Carbon split](data.md#train-on-carbon-sites-and-forces) contains 32.1 million training hydrogen sites but only [57 near the compressed gear contact](data.md#what-the-search-found). An atomistic control can use all the measured vectors, including those too small or too ambiguous for a language question. The aim here is to estimate how a single hydrogen responds if the other atoms stay put. This complements the language designer and the independent electronic checks.

## Freeze the experiment

Use the [fixed split and objectives](../configs/hydrogen.json). The existing contact and trajectory findings motivated this diagnostic. No coefficients or penalties may depend on the gear calculations or either held-out split.

1. Fit every hydrogen site in the 1,612,398 training frames of AtomPile Carbon. Pure carbon frames supply zero rows. Use the aligned forces in their original units and retain repeated calculations. Include extreme forces with weight `1 / (1 + (|F| / 5)²)` for fitting, where F is in eV/Å. Do not apply the optional close-pair exclusion here.
2. Use a linear energy and its negative Cartesian gradient. Fit the angular and pair-only versions on the full training split. Also fit the angular model on a fixed one-in-64 geometry sample and on the full training set after excluding all copies of the 56 distinct geometries containing a compressed match. The sampling rule uses the first six bits of the exact geometry digest so duplicates stay together. No fitted arm receives the collection identity, electronic method or atomic forces as inference inputs.
3. Select a separate ridge penalty for each arm on validation by the same weighted loss. Scale the penalty on each coefficient by the larger of one and the mean weighted squared norm of that force basis over training sites. Preserve the data split, feature order and weights before scoring test or reserved trajectories.
4. The primary contrast is angular minus pair-only on the mean length of the vector error across **all 5,110,059 test hydrogen sites**, in eV/Å without weighting. Lower is better. Show performance by source, including the unmodified zero predictor. Evaluate all 392,264 reserved MD22 hydrogen sites separately. Frames from the same trajectory are correlated. These averages describe these datasets.
5. After fitting, inspect the already studied [57-atom fragments during motion](contacts.md#does-the-disagreement-persist-during-motion). Compare the energy change for each proposed step, the force along the bushing direction, and the regret of choosing among the three displacements. Preserve nonconverged electronic calculations. This is a retrospective check of transfer to a rare geometry.

## Energy and force

All distances are in Å. There are 25 equally spaced radial centers for each of C–H and H–H from 0.40 in steps of 0.09. A force coefficient multiplies a cubic B-spline of the centered distance divided by the spacing. Its energy uses the integral of that spline from the given distance to the outer edge. A positive force coefficient repels the corresponding atoms.

For C–H–C, H–C–H and H–C–C, put the angle at the middle atom. Multiply a Legendre polynomial of its cosine, degree zero through three, by a product of two radial factors, one on each leg. Each factor uses powers zero through two of a centered, scaled length and a smooth quintic switch. For identical elements at the ends, average over both orders and keep only the six unordered power combinations. There are 24, 24 and 36 angular coefficients. The [configuration](../configs/hydrogen.json) gives the radial mean, scale, start and end of the switch. Include periodic images whenever a frame declares periodicity.

Only differences for a displaced hydrogen have a physical interpretation in this fit. Pure carbon interactions, absolute energy, charge, spin and longer-range forces remain unresolved. The training labels combine several electronic methods. Use the control to study local transfer. It cannot stand in for an electronic-structure calculation or the complete machine simulator.

## Try a site

From the checkout with the reader installed, use the [saved fit](../weights/hydrogen.json). This runs offline with NumPy. Give one plain, nonperiodic XYZ in Å with C and H only. Count atoms from zero, ignoring the XYZ header. Keep the reference fixed.

```sh
nanollm hydrogen examples/contacts/h15558-2-damped.xyz --center 28 --relative-to 7
```

Here H28 on parent C20 is 1.30007 Å from bushing C7. The unit vector points **from C7 to H28**. The projected force is +0.04706 eV/Å. The predicted energy changes are −0.427 meV for moving 0.01 Å away and +0.470 meV for moving toward C7. The predicted choice is away. [On this same 57-atom fragment](contacts.md#what-changed-at-001-å), GFN2-xTB and PBE-D3(BJ) also favor moving away but give changes of −27.68 and −35.95 meV. Getting the sign right can hide a large error in magnitude.

Use `--arm pair`, `--arm small` or `--arm omit` to change the fit. `--distance` gives the step length in Å. `--report` saves a new JSON including the input and model hashes, vector, projection in eV/Å and changes in eV. For an arbitrary direction use the [Python API](../src/nanollm/hydrogen.py).

```python
from pathlib import Path
from nanollm.hydrogen import Hydrogen
from nanollm.sites import read_xyz

model = Hydrogen.load("weights/hydrogen.json")
z, x = read_xyz(Path("examples/contacts/h15558-2-damped.xyz"))
print(model.force(z, x, 28))
print(model.change(z, x, 28, [0., 0.001, 0.]))
```

## Which part helped?

**The angles made a much bigger difference than the number of training examples.** On the primary test, adding the angular terms reduced the mean length of the force error by 0.12283 eV/Å (36.6%). Using 32,116,391 sites instead of 497,722 with the same angular basis reduced the error by 0.000056 eV/Å. The smaller fit had slightly lower root mean squared error. This comparison covers just one sample, one basis and this mixture of sources. It says little about the training needs of a larger model.

| Split or source | H sites | Zero | Pair only | Angular on sample | Angular excluding matches | Angular on all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 4,110,125 | 0.11482 | 0.11620 | 0.09970 | 0.09933 | 0.09933 |
| **Test** | **5,110,059** | **0.60166** | **0.33561** | **0.21284** | **0.21278** | **0.21278** |
| ↳ OMol25 | 3,876,654 | 0.74374 | 0.40034 | 0.24424 | 0.24425 | 0.24425 |
| ↳ OMC25 | 1,172,172 | 0.05331 | 0.09950 | 0.09725 | 0.09684 | 0.09684 |
| ↳ ANI-2x | 39,618 | 2.41814 | 0.76552 | 0.40040 | 0.40311 | 0.40310 |
| **Reserved MD22** | **392,264** | **0.86624** | **0.34994** | **0.25457** | **0.25443** | **0.25444** |

Values are means in eV/Å. The indented rows are included in test. See [all sources and ranges](../reports/hydrogen-evaluation.csv) or the [full scores](../reports/hydrogen-evaluation.json). The angular prediction improved over pair only on all 18 test sources. **Six sources favored zero** over both, including OMC25. For the 784,674 test sites with reference magnitude at most 0.05 eV/Å the angular error averaged 0.09789 against 0.02333 for zero. At the other extreme the 291 sites above 30 eV/Å gave 11.076 for angular and 10.244 for pair only. Every one is included in the headline number.

On the two reserved MD22 trajectories the angular model reduced mean error by 27.3% relative to pair only. Among the 392,091 sites above 0.05 eV/Å, the mean cosine between predicted and recorded force was 0.9011, with positive projection on 389,247 sites. The continuous force and the six-way decision below are different tests.

## How much can eight neighbors tell us?

Return to the [same reserved frames](training.md#did-the-force-adapter-transfer) that tested GPT-OSS. Keep just the two H sites per frame, for 256 frames. Include small and ambiguous forces. Each method picks one of six signed local axes. The answer is the axis most aligned with the measured force. A positive projection indicates that an infinitesimal step should reduce energy.

| Rule | Best of six, out of 512 | Positive | Mean cosine |
| --- | ---: | ---: | ---: |
| Away from closest atom | 138 | 218 | −0.1253 |
| GPT-OSS placement adapter | 126 | 204 | −0.1525 |
| GPT-OSS force adapter | 214 | 305 | 0.1628 |
| Earlier radial fit | 367 | 486 | 0.7166 |
| Pair fit, rounded neighbors | 393 | 496 | 0.7625 |
| Angular fit, rounded neighbors | **437** | **505** | **0.8274** |
| Angular fit, all coordinates | 437 | 505 | 0.8274 |
| Best axis from measured force | 512 | 512 | 0.8776 |

The two new prompt calculations used just the eight element names and offsets printed to 0.001 Å. Using the original eight offsets changed four angular choices, with two additional agreements and two losses. Including the other atoms changed no further choices. The information in the prompt suffices for many of these decisions. The training budgets and targets differ substantially. The angular model used millions of vectors and knows the differentiated form of a local energy. This is a diagnostic comparison on two trajectories. See [every choice and all six projections](../reports/hydrogen-directions.csv) and [the split by trajectory](../reports/hydrogen-directions.json).

## Reproduce the control

The [training receipt](../reports/hydrogen-fit.json) records all validation losses. All four fits chose the smallest penalty tried, 10⁻⁷. Omitting the 56 geometries removed 894 training hydrogen sites. The two [independent fits](../reports/hydrogen-replication.json) used different processor architectures and batch sizes. Their largest absolute coefficient difference was below 1.21 × 10⁻⁹. Scoring with the Spark coefficients gave identical counts and a maximum absolute difference below 2.5 × 10⁻¹⁴ over 1,464 floating point results. Both machines produced byte-identical direction tables.

Run from the project root with the [Carbon edition](data.md#train-on-carbon-sites-and-forces), [contact examples](data.md#train-on-the-contact-sites) and parent snapshot in their default locations. Use a C compiler for streaming and the ASE extra for the independent derivative check. Choose a fresh output folder.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
work=runs/try-hydrogen
mkdir -p "$work"
python scripts/check_hydrogen.py --out "$work/derivatives.json"
python scripts/hydrogen_fit.py --batch 157 --model "$work/weights.json" --out "$work/fit.json"
python scripts/hydrogen_evaluate.py --replica "$work/weights.json" "$work/fit.json" --out "$work"
python scripts/hydrogen_evaluate.py --out "$work"
python scripts/hydrogen_directions.py --out "$work"
```

The last two commands use the frozen coefficients. To score the replica separately, run `hydrogen_evaluate.py` with `--model "$work/weights.json" --fit "$work/fit.json" --out "$work/replica"`. The [gradient comparison](../reports/hydrogen-basis.json) covers 2,446 neighborhoods, including periodic images. It checks force implementation and sign, independent of predictive accuracy.

## Transfer to a moving gear

[Inspect the same contact at different times](../examples/contacts/moving.html#2586-10). Choose Angular, Pair or AIREBO above the time trace. The curves show how much extra energy the chosen step would cost according to GFN2-xTB. The [Moving Contacts protocol](contacts.md#does-the-disagreement-persist-during-motion) keeps each snapshot fixed except for the selected hydrogen.

**A high agreement rate can be trivial.** On all 3,360 primary observations the angular model chose to move toward the bushing, the action favored by GFN2-xTB on 3,298 of them. Predicting that choice regardless of the coordinates gives exactly the same 98.2% agreement. Both the smaller fit and the fit excluding compressed examples also made that same choice everywhere on the primary subset.

| GFN2-xTB reference | H observations | Always toward | Pair only | Angular | Pair error, eV/Å | Angular error, eV/Å |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm, driven, after start | 3,360 | 3,298 | 3,158 | 3,298 | 1.378 | 0.540 |
| ↳ Within 1.65 Å of bushing | 960 | 898 | 768 | 898 | 0.351 | 0.902 |
| ↳ Farther than 1.65 Å | 2,400 | 2,400 | 2,390 | 2,400 | 1.789 | 0.395 |
| Unheated, driven, after start | 960 | 0 | 0 | 758 | 3.755 | 2.798 |
| Heating, including start | 616 | 564 | 552 | 589 | 1.593 | 0.649 |
| Start of drive | 72 | 56 | 52 | 66 | 1.922 | 1.062 |

The three counts after sample size are agreements on the lowest of the three energies. Error is the mean absolute difference between the predicted and GFN2-xTB **projected** forces on H. Within 1.65 Å the pair fit estimates that component better even though it picks the lowest-energy step less often. Across all 4,908 distinct fragment geometries the angular fit makes 4,620 correct choices against 3,690 for pair only and 3,842 for always toward.

The mean excess GFN2-xTB energy on the primary subset was 0.080 meV for Angular and 0.488 meV for Pair. On the 960 unheated observations Angular cost 9.854 meV on average and Pair 56.439 meV. Always moving away matched all 960 electronic choices there. Thermal preparation, motion and contact geometry change together. None of these simple comparisons isolates the effect of temperature.

- [Observation 1523](../examples/contacts/moving.html#1523-10) has a gap of 1.282 Å. Angular estimates a 14.65 meV energy decrease for moving toward the bushing. GFN2-xTB estimates a 7.96 meV increase instead and favors moving away.
- [Observation 1465](../examples/contacts/moving.html#1465-10) is one of seven primary cases where GFN2-xTB favors no movement at all. At this resolution the step away costs just 0.0074 meV.
- [Observation 1252](../examples/contacts/moving.html#1252-10) is an unheated contact at 1.30008 Å. Angular and GFN2-xTB both favor moving away, but the angular estimate is −0.48 meV versus −27.93 meV for GFN2-xTB. [At another unheated site](../examples/contacts/moving.html#4709-10) the fit even reverses its choice at a very similar separation.

Recompute from the [Moving Contacts supplement](contacts.md#does-the-disagreement-persist-during-motion) with `python scripts/hydrogen_motion.py --out runs/try-hydrogen`. The [compressed CSV](../reports/hydrogen-motion.csv.gz) keeps one row per observation, including repeated starting coordinates. The [report](../reports/hydrogen-motion.json) also scores AIREBO as the reference and gives the PBE comparison on complete triples only. A missing PBE choice stays blank. Each fit uses the original coordinates of the entire capped fragment. Predictions retain nine decimal places in eV or eV/Å, with a check that rounding preserves every choice. The training target did not include any of the moving-contact calculations.
