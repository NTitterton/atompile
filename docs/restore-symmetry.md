# Does the gear need all six changes?

The [self-play finalist](eight-moves.md#which-individual-designs-go-to-direct-contact) has cut 1 at sites 0, 2, 4, 11, 13 and 15. Put cut 0 back in all six places and we have the repeating wheel, Uniform. It passed 78 starts on the two fine contact fields. The model's wheel passed 80. We want to know whether a simpler pattern can do everything those six changes achieved.

## Try every subset

The [protocol](../configs/restore-symmetry.json) fixes all four designs from the [flexible test plan](flexible-finals.md#which-teeth-enter-this-test) before measuring any new subsets. Each changed site has just two settings, its final cut or 0. The two-cut model’s answer happens to be one of the subsets of the whole-rim self-play answer.

| Starting from Uniform, apply | Changed sites | Subsets |
| --- | --- | ---: |
| Eight Moves self-play | 0, 2, 4, 11, 13, 15 | 64 |
| Eight Moves local rule | 2, 9 | 4 |
| Two Cuts designer | 0, 11 | 4 |
| Two Cuts search | 7, 9 | 4 |

All 69 distinct oriented drawings are balanced. Each gear pair has mass 115,570.736 Da. The number of changes measures how many sites depart from Uniform. An intermediate arrangement with fewer edits can have less rotational symmetry. The order here is a way to analyze the geometry. The model actually filled eight pairs on a different initial rim.

## What must a simpler wheel keep?

For the six-site gear, a strict subset qualifies if it keeps **every start that passed on the complete design** and delivers at least as much mean work credit. We will count all such subsets. Prefer fewer changes, then more passes, then higher credit and finally the smaller drawing in digit order. The empty subset counts. The full design cannot qualify as a simplification of itself.

A second, weaker comparison only asks for at least as many passing starts and at least as much credit. A design can pass this test by trading an old start for a new one. Report both tests on the other three families as well. They describe individual designs found by different searches. None is a fresh evaluation of the policies.

## What does an edit contribute?

For a single site we can compare two wheels that differ only there. The answer may depend on the other five choices. Try adding all six edits to Uniform in every possible order. A site is first in 120 orders, last in 120 and somewhere in the middle in 480. Its **Shapley value** is its average contribution across all 720 orders. Compute it separately for passing starts and credit, keeping integer sums until the end. The six values together must reproduce the total change from Uniform.

Also compare the full change with the sum of the six edits made separately. Count the paths where neither credit nor pass count ever falls. Then make the test stricter by requiring every previously successful start to keep working at every step.

## What needs a new simulation?

[Rim Survey](rim-survey.md) already has 27 of these wheels. [Eight Moves](eight-moves.md) has eight, six of which are in both. Compare all six overlaps exactly, including the trajectory digests. Reuse the 29 distinct measurements. Recompute Uniform and the six-edit wheel as controls along with the other 40 new wheels. Each traversal calls for 53,760 launches. Repeat the calculation with the work scheduled in reverse.

Every wheel faces the [original five brakes](five-brake-design.md) at 5 and 1.25 fs. A start has to pass all ten launches to count. Use the mean credit at both steps on joint passes and zero on the rest. Divide the integer total by 256,000,000 for the score. We preserve the shaft positions and the orientation of each drawing, even when two drawings are rotations of each other.

The fields interpolate rigid contact forces. An improvement here still needs independent direct contact and flexibility checks.

## Reproduce the comparison

Start from a checkout with the [contact kernels](../AGENTS.md#checks) and [fine contact fields](indexed-motion.md#rebuild-the-fields). Set `FIELDS` to the field directory and `WORK` to a different, unused folder. The [runner](../scripts/workshop/restore_symmetry.py) checks the six shared histories before it can begin a traversal.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tool=scripts/workshop/restore_symmetry.py
python "$tool" confirm
PLAN=$(shasum -a 256 reports/restore-symmetry-plan.json | cut -d' ' -f1)
for phase in measure repeat verify
do
    python "$tool" "$phase" --root "$WORK" --fields "$FIELDS" --workers 3 --plan "$PLAN" || exit 1
done
```

For new results use `plan` before `confirm` and `record` before `verify`. Each writes to fresh paths only. The first two phases in the loop can take `--limit` to restrict how many new complete wheels to measure before stopping. Complete the first traversal before starting the second.

After publication the [reader](../src/atompile/restore_symmetry.py) can recompute the scores, contributions and path counts on CPU from the public records. Set `RESULT` to the SHA-256 of `reports/restore-symmetry.json`. No measurement directory or force fields are needed for that step.

```sh
python "$tool" check --plan "$PLAN" --result "$RESULT"
```

Within a family the first nonzero site corresponds to the lowest bit of the subset index. A set bit keeps its change. Index zero always represents Uniform. Each recorded mask has 128 bits, with the lowest bit for start zero. For each site divide `sums.robust` by `orders` for its average contribution in starts. Divide `sums.credit` by `orders` and by 256,000,000 for the contribution to the mean work score.

## Which drawings are new?

The [sealed list](../reports/restore-symmetry-plan.json) contains 76 entries across the four families and 69 distinct oriented wheels. All six shared measurements agreed byte for byte. The two controls go first in the 42-wheel queue on the first traversal. We also recreated the 69 drawings by expanding the nonzero digits of the four finalists independently. No drawing or rotation of it appeared among the 7,680 [Reward Steps](reward-steps.md) answers, 7,680 [Shuffled Cuts](shuffled-cuts.md) answers or 512 [Three Neighbors](three-neighbors.md) drawings.
