# What can a second bridge buy?

Two carbon paths can help each other carry a load. Changing both can also redirect stress in a way neither edit predicts alone. Can a model trained on drawings with **one** restoration propose a better support structure with **two**?

Take the same 16-tooth gear and driver as [Restored Paths](restored-paths.md). Remove six paths from the wheel and restore two others. Keep the teeth and hub fixed. Choose the eight paths all at once. There are three sizes of edit. Even the smallest saving leaves the pair lighter than [Move 42](trim-exchange.md), which weighs 122,294.479 Da.

| Fewer carbons | Fewer hydrogens | Fewer carbon bonds | Pair mass, Da | Ways to make six cuts | Ways to include two restorations |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 8 | 28 | 122,094.239 | 842 | 100,043 |
| 20 | 8 | 36 | 122,046.195 | 5,605 | 551,946 |
| 24 | 8 | 44 | **121,998.151** | 16,097 | 1,772,033 |

These counts cover the [programs](../src/atompile/two_bridges.py) allowed by the carbon graph. Each specifies six increasing removal numbers from 0 to 19 and two increasing restoration numbers from 0 to 76. Internally we add 20 to restoration numbers to index a single list of 97 paths. Reject paths that overlap or share a carbon bond. A full drawing must also pass the geometry checks, including hydrogen clearance, coordination, connectivity and balance. Each cut removes more than one carbon. The same pair of repairs can be available on many wheels.

## How much does an interaction matter?

The [elasticity calculation](../src/nanollm/workshop/two_bridges.py) holds the hub and applies torque on each of four rim diameters. To estimate the change in twist, divide the original stiffness by the changed stiffness and subtract one. A result of 0.02 means two percent more twist. Keep opposite signs separate when using the original signed twists.

1. For each of the 97 edits, solve the changed carbon network in isolation. Sum the eight individual changes for a first estimate.
2. For each of the 4,612 compatible pairs, solve the network again with both changes. Subtract both individual contributions. Add one such correction for each of the 28 pairs in a drawing for a second estimate.
3. Bound the resulting ratio between one quarter and four. Estimate the margin to the nearer edge of the 20–40 millidegree band. The worst of eight signed margins is the score.

For example, if two removals individually increase twist by 1% and 2% but together increase it by 5%, their interaction adds two percentage points. The approximation can miss changes that depend on three or more edits.

An isolated removal can unbalance a wheel. A second edit on the other side can restore balance. We keep carbon-network terms for these intermediate states, record the reason a complete geometry fails and check each *finished* drawing independently. A missing solve contributes zero for the affected term and prevents its use in an interaction. This makes the approximation defined even when a response cannot be estimated.

## How does a wheel qualify?

The [primary test](../configs/two-bridges.json) gives the self-play ensemble one proposal at 121,998.151 Da. It must resolve, pass all eight signed tests and return after unloading at 1,070 pN nm. The test uses the same single-step AIREBO procedure as [Four Cuts](four-cuts.md). Success at one of the heavier masses will be reported separately. The design method cannot see a solved eight-path proposal before committing to a shortlist. The earlier edit measurements, a search with several elastic solves and the final force tests have different costs.

These tests measure how an isolated wheel bends. The driver counts toward mass but does not push the gear during this test.

## Rebuild the interaction table

Use the [project environment](../AGENTS.md#checks) with the machine files installed. The first pass solves directly on the carbon graph. The reverse pass uses the complete capped drawing wherever geometry permits and solves the carbon graph again elsewhere. Every record must repeat at the stored precision. Both passes use the same elastic model.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tool=scripts/workshop/two_bridges.py
python "$tool" inputs
for step in measure repeat verify
do
    python "$tool" "$step" --root runs/two-bridges
done
```

Run `record` before `verify` for a new table. Run `check --sha256` with the SHA-256 of the table to reproduce all terms, all three ordered search spaces and their digests without solving the networks.
