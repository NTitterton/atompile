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

The [reader](../src/atompile/restore_symmetry.py) can recompute the scores, contributions and path counts on CPU from the public records. Set `RESULT` to the SHA-256 of `reports/restore-symmetry.json`. No measurement directory or force fields are needed for that step.

```sh
python "$tool" check --plan "$PLAN" --result "$RESULT"
```

Within a family the first nonzero site corresponds to the lowest bit of the subset index. A set bit keeps its change. Index zero always represents Uniform. Each recorded mask has 128 bits, with the lowest bit for start zero. For each site divide `sums.robust` by `orders` for its average contribution in starts. Divide `sums.credit` by `orders` and by 256,000,000 for the contribution to the mean work score.

## Which drawings are new?

The [sealed list](../reports/restore-symmetry-plan.json) contains 76 entries across the four families and 69 distinct oriented wheels. All six shared measurements agreed byte for byte. The two controls go first in the 42-wheel queue on the first traversal. We also recreated the 69 drawings by expanding the nonzero digits of the four finalists independently. No drawing or rotation of it appeared among the 7,680 [Reward Steps](reward-steps.md) answers, 7,680 [Shuffled Cuts](shuffled-cuts.md) answers or 512 [Three Neighbors](three-neighbors.md) drawings.

## Trace an edit in AtomPile

[Download Tooth Subsets on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/tooth-subsets) to inspect individual starts, the 204 possible additions and all 726 paths. The verified manifest SHA-256 is [`c486e141c41a1835d51e38abc9c12ea1c6c297d108025deea9a31493040c6815`](https://huggingface.co/datasets/nicktitterton/atompile/blob/fdee6cf07b7160c6767a0ab651ba7dc5a2d548cb/manifest.json).

Use the [data tools](data.md) from a checkout with the hub dependencies installed. Download all tables once with `python scripts/download_experiments.py tooth-subsets`. Then these examples run on a CPU without a model or simulator.

```python
from atompile import tooth_subsets as p

db = p.evidence()
full = p.load(db)
part = p.load(db, keep=[0, 11])
assert part["drawing"] == p.load(db, "learned")["drawing"]
print(part["passes"], part["credit"] / 256_000_000)

# Compare the same initial state in two different mechanisms.
for gear in (part, full):
    one = p.start(db, gear["drawing"], 127)
    print(one["drive"], one["condition"], one["robust"])
    for step, obs in one["steps"].items():
        print(step, obs["passed"], obs["micro_eV"])
```

The `members/recorded` table suffices for `load`. Omit `keep` to get the finalist, or pass an empty list for Uniform. The two-edit design at sites 0 and 11 appears in more than one family. Group by the oriented drawing if you need distinct wheels. The `drawings/recorded` table suffices for `start`. The ten pass bits always exist. Energy sums exist only when a start passed all five loads at that time step.

```python
path, edits = p.follow(db, "league", [15, 13, 11, 4, 2, 0])
for e in edits:
    print(e["site"], e["gain"], e["loss"], e["credit"] / 256_000_000)
assert sum(e["robust"] for e in edits) == 2
print(path["matched"], path["first_loss_or_score"])

# Reconstruct all four families, all 69 atomic drawings and the published grades.
print(p.replay(db))
```

Use `edges/recorded` and `orders/recorded` together for `follow`. Every order begins at zero changes. The first count or score drop and first lost start or score drop are reported as one-based move numbers. A missing value means there was no such move. For each site, multiply each edge's contribution by its `orders` entry, the number of paths through that edge. Sum these products and divide by the number of paths in the family to get the site's Shapley value. Use 64-bit integers for sums over paths.

## Which changes can we undo?

**No smaller subset kept all 80 starts and at least as much work.** But one five-edit design passed *more* starts. Undoing the change at site 4 raised the total to 82 and mean credit from 0.398148 to 0.412378. It gained eight starts and lost six. For a gearbox that must work from a particular orientation, the trade matters.

| Design family | Full design | Subsets matching or beating the total and work | Also keep every passing start |
| --- | ---: | ---: | ---: |
| Two-cut designer | 73 | 3 | 0 |
| Two-cut search | 82 | 0 | 0 |
| Eight-move self-play | 80 | 1 | 0 |
| Eight-move local rule | 83 | 0 | 0 |

Across the [69 wheels](../reports/restore-symmetry.json), 5,248 of 8,832 starts passed all ten launches. We repeated 53,760 launches in the opposite order and checked the two recomputed controls against earlier [measurements](../reports/restore-symmetry.json.gz). A second calculation enumerated all 726 orders in the four families.

### Do the edits help one at a time?

Adding the six edits separately to Uniform would suggest a total loss of 13 starts. Together they **gained two**. The table gives the change in passing starts caused by adding each edit. A site’s contribution in the middle of the sequence depends on which other sites have already changed.

| Site | Added first | Added last | Average over all 720 orders |
| ---: | ---: | ---: | ---: |
| 0 | −2 | +6 | +0.283 |
| 2 | −1 | +4 | +1.133 |
| 4 | −7 | −2 | −2.933 |
| 11 | −3 | +7 | +1.033 |
| 13 | −2 | +3 | +1.167 |
| 15 | +2 | +2 | +1.317 |

There was **no order** from Uniform to this finalist that avoided a drop in work or count at some step. A designer that only accepts a single change when both measures hold or improve would miss this particular path to a better gear. A search that can make two changes together has different options. The five-edit alternative `1010000000010101` is a discovery on these fields and still needs direct tests. We keep the original nominations.

## Explore each combination

The [Six Teeth viewer](../site/README.md#which-teeth-matter) replays the integer credit and pass masks from the 69 drawings. Compare a particular start, examine how the value of a site depends on earlier edits and export the geometry. The offline browser checks cover all 726 orders across the four finalists.

The [direct test of five edits](five-edits.md) follows the single alternative that traded six starts for eight in screening. It preserves the original model comparison and checks the identities of the starts gained or lost.
