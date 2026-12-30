# How far does the gear drift over 24 pushes?

A gear might return within 0.01 Å after every individual cycle yet move further away from the starting position over a series of pushes. The [previous test](prepared-gears.md) always starts from the same reference. Here each released state becomes the next starting point, even after a resolved cycle that missed the target. A position change can persist, reverse or grow.

We chose the [sequence and scoring](../configs/load-sequences.json) with the original [service measurements](service-loads.md) and [repair choices](return-exchange.md#which-edits-did-the-models-choose) visible. The independent tests on the prepared and edited gears were running. We had not read their outcomes.

## Follow the same gear through every cycle

Start with the 96% irregular gear in its initial equilibrium. For a second entry, give it the extra negative 1,265 pN nm pulse on sectors 0 and 4 and use its earlier released coordinates. A third entry starts fresh after the [edit nominated by GPT-OSS](gear-recovery.md#inspect-the-proposed-repair). All three weigh 130,736.706 Da with their drivers. Compare the 96% repeated pattern, the lighter 92% irregular design and the solid control with trimmed teeth, each starting from its initial equilibrium.

* **Descending** starts with the high torque, then the middle and finally the low torque. At each setting apply the negative and positive torques on sectors 0 and 4, then 1 and 5, 2 and 6, and 3 and 7.
* **Ascending** starts again from the original reference for this entry and follows the entire list in reverse. It finishes with the push that shifted the original 96% gear.

This gives 24 steps per path at nominal torques of 875, 1,070 and 1,265 pN nm. Verify the first push and return against the corresponding independent test. Retain each path’s complete order when repeating the experiment, and run the two paths in the opposite order in a new process.

## Keep two references

At each step measure twist relative to the last unloaded state. Require 20–40 millidegrees along the push, a maximum shift after release of at most 0.01 Å and a change in energy of at most 0.00001 eV in magnitude.

Also keep the very first unloaded coordinates of this path, after the extra cycle for the prepared gear. Check every returning atom and the total energy against that reference using the same limits. The hub stays fixed. Include hydrogen and use the original atom order, without fitting a rotation. Stop at an unresolved load or return and count the remainder as failures.

**Can the prepared gear pass all 48 steps?** Give the same score to each other entry. Report the step of the first miss, changes relative to starting each test independently and the largest drift along each path. A prepared pass costs one extra cycle per path. One traversal in each order cannot establish a fatigue lifetime. These are static relaxations of a supported gear.

## Repeat the two paths

Use the [same AIREBO library and potential](service-loads.md#repeat-the-experiment) and both sets of the original Service Loads state files. Set `STARTS` to the Service Loads directory and `WORK` to a separate output directory. Keep the configuration in [the locked plan](../configs/load-sequences.json).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
job=scripts/workshop/load_sequences.py
set -- --library "$LIBRARY" --root "$WORK" --starts "$STARTS"
python "$job" inventory "$@"
for role in untreated prepared edited regular light solid
do
  python "$job" measure "$@" --role "$role"
  python "$job" repeat "$@" --role "$role"
done
```

The simulator saves each completed step individually, including the ordered coordinates, forces, and the release. The reader checks the input reference, the loaded position and then the release against both their fitted forces and the original atom order. In the ledger, `from` identifies the exact unloaded state used for each step. The two paths start from separate copies of the same state. The prepared copies come from the earlier repeated negative release.

Use the two independent comparison reports when scoring. Only `check` works without the simulation directories. Substitute `record` for the first verification on a clean build.

```sh
set -- "$@" --prepared "$(sha256sum reports/prepared-gears.json | cut -d' ' -f1)" \
            --edited "$(sha256sum reports/return-exchange.json | cut -d' ' -f1)"
python "$job" verify "$@"
python "$job" check "$@"
```

## When did the order matter?

**The prepared gear passed 48 of 48 steps.** Each of its two paths cost one extra push and release before the first scored load. The largest displacement from either prepared reference over all resolved releases was 0.000000801 Å. The largest absolute change in energy was 0.00000000434 eV. The solid gear also passed every step.

| Entry | Pair mass, Da | Descending, out of 24 | Ascending, out of 24 | Local passes, out of 48 |
| --- | ---: | ---: | ---: | ---: |
| 96% irregular, prepared | 130,736.706 | 24 | 24 | 48 |
| 96% irregular, untreated | 130,736.706 | 0 | 23 | 46 |
| Same mass, trained edit 63 | 130,736.706 | 0 | 15 | 15 |
| 96% repeated pattern | 130,548.392 | 18 | 18 | 36 |
| 92% irregular | 125,077.509 | 18 | 18 | 36 |
| Solid interior, trimmed teeth | 136,335.168 | 24 | 24 | 48 |

**The untreated gear settled on the first descending step.** The negative 1,265 pN nm load on sectors 0 and 4 left an atom 0.22262 Å from its initial site. The energy fell by 0.04030 eV. All 23 remaining steps passed relative to the immediately preceding unloaded state, but none returned to the original coordinates and energy. Checking only one step back would hide the persistent shift. In the other order, the first 23 passed and the last calculation was unresolved.

**Edit 63 stopped early in both orders.** The first descending calculation and the sixteenth ascending calculation were unresolved. Count all unrun steps as misses. This is the same edit the three trained strategies nominated before the [independent load tests](return-exchange.md#did-the-first-choice-fix-all-24-cycles). Its 15 successes here are distinct from its 22 of 24 under resets. The regular and lighter gears missed six high-load steps each way. Their outcomes agreed with the individual trials.

Two traversals on the same Spark reproduced the [full order and grades](../reports/load-sequences.json) and [raw observations](../reports/load-sequences.json.gz). These are sequences of static relaxations in one force field. They do not measure wear over time.
