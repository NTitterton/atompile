# nanoLLM

**Can a language model design a lighter machine, atom by atom, and still make it turn?** We train GPT-OSS-120B to choose mountings and edit hydrocarbon gears. In self-play a second policy looks for a load or a starting position that breaks the design. AtomBench compares their choices with the original model, physical estimates and search.

[**1.0.0 guide**](docs/release-1.0.md) · [Downloads](https://github.com/NTitterton/atompile/releases/tag/v1.0.0) · [Open the 3D gallery](site/README.md) · [See the studies](examples/assembly/README.md) · [Run a benchmark](docs/atombench.md) · [Get AtomPile](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0) · [Get the adapters](docs/release-1.0.md#read-the-release-record) · [Study index](docs/INDEX.md)

[![A blue eight-tooth gear meshes with a larger orange gear. Thin branching supports connect the hub to a hollow rim. The scale bar is two nanometres.](examples/assembly/compact-cd.png)](docs/balanced-rim.md#one-repair-clears-both-limits)

*Restoring two carbon chains produced the lightest passing control in a [68-drawing static test](docs/balanced-rim.md), at 112,412.754 Da. It passed only [21 of 64 starts](docs/compact-drive.md) at its better spacing. All results here are simulations.*

## Try it

[**Download the 89-page gallery**](https://github.com/NTitterton/atompile/releases/download/gallery-guide-20270102/gallery.zip) (106.95 MB). Extract the folder and open `index.html`. Open the guide to search the other 88 pages. Try the six changes in any order, compare 13 lighter designs or play the benchmark. [Verify the download](https://github.com/NTitterton/atompile/releases/download/gallery-guide-20270102/SHA256SUMS).

**Try one edit.** In the [Guide](site/README.md#search-the-lab), choose **Undo six edits**. Turn off site 4 and select **Inspect**. Choose **Torque · rolling · forward**. At opening 4 the new wheel loses a working start. Change just the opening to 7 and the new wheel wins.

Across the 128 starting conditions in the screening simulation, that edit [gained eight starts and lost six](docs/restore-symmetry.md#which-changes-can-we-undo), all under torque. The [direct contact test](docs/five-edits.md) follows the same gear into a more detailed simulation.

| Try next | What to look for |
| --- | --- |
| [Watch a wheel evolve](site/README.md#a-wheel-evolves) | Trace how branching supports change as the search moves carbon between them. Save the geometry of any generation. |
| [Cut weight from a gear](site/README.md#cut-the-weight) | Compare 207 wheels under eight loads. [Follow one atom](site/README.md#follow-a-single-carbon) as the rim bends. |
| [Design two teeth](site/README.md#two-cuts-five-brakes) | Compare your cuts with GPT-OSS under five loads. Then [replay eight moves](site/README.md#replay-eight-moves) for a complete rim. |
| [Compare model answers](site/README.md#try-an-atombench-exercise) | Inspect the 12 drafts that decided the [main repair comparison](docs/direct-events.md#what-did-the-public-questions-measure) between frozen GPT-OSS and self-play. |

The gallery works without a server or model download. The [1.0.0 gallery](https://github.com/NTitterton/atompile/releases/download/v1.0.0/gallery.zip) preserves the release version. For a local checkout, [open the site](site/README.md) or [build a portable copy](site/README.md#build-a-portable-copy).

### Score a player with Python

[Download AtomBench](https://github.com/NTitterton/atompile/releases/download/v1.0.0/atombench.pyz) and run these commands with Python 3.11–3.13. They use only the standard library. You can also [build it from source](docs/atombench.md#start-offline).

```sh
python atombench.pyz show output.000
python atombench.pyz replay base
python atombench.pyz verify
```

[Try the questions](examples/benchmark/README.md#try-it-yourself) or [submit your own model](docs/atombench.md#run-your-model). The 384 practice questions cover seven events, including torque under a mass limit, the lightest compliant pair and repair. Two [transfer tests](docs/atombench-transfer.md) bring the total to [608 answer-free problems](docs/atombench-data.md). Each event keeps its own units. The research checkout adds [512 launch repairs](docs/neighbor-repairs.md#play-the-512-follow-up-questions) and [2,048 challenges where every previous success must survive](docs/protected-starts.md#try-the-preserve-questions).

### Choose a starting point

| Product | What you get | Start here |
| --- | --- | --- |
| **AtomPile** | 36,028,913 atomistic frames, forces, training questions, design programs and measured trials | [Read one table](GUIDE.md#explore-atompile-offline) · [Data guide](docs/data.md) |
| **nanoLLM** | GPT-OSS-120B adapters, saved decisions and optimizer records | [Try one placement](docs/training.md#try-the-placement-model) · [Choose a model](docs/training.md) · [Replay on CPU](docs/full-turns.md#replay-gpt-oss-on-a-cpu) |
| **Environment** | Simulated gears and bearings, duels, edit budgets and fixed opponents | [Python, Gymnasium and PettingZoo](examples/drive/README.md#gymnasium-and-pettingzoo) |
| **AtomBench** | Offline questions, graders, human practice and model comparisons | [CLI and scoring](docs/atombench.md) · [Only the prompts](docs/atombench-data.md) · [Recorded scores](docs/machine-practice.md#what-did-the-models-get-right) |

## What worked

**The edits interact.** [Small changes to the rim](docs/restore-symmetry.md#which-changes-can-we-undo) behaved differently together and alone. Adding the effects of six individual edits would predict 13 fewer passing starts. The wheel carrying all six gained two. An optimizer that required every single edit to improve both coverage and work would have missed it.

**The benefit of self-play depends on the test.** On 480 two-tooth design questions, self-play gained 103 successful starts over supervised training in a quick simulation. [At smaller timesteps](docs/fine-cuts.md#does-the-advantage-survive) that fell to nine out of 61,440. The interval for the work difference included zero. A [local rule using three neighboring teeth](docs/separate-cuts.md#does-separating-the-answers-help) remains a strong baseline.

**The shape at startup matters.** [Move 42](docs/prepared-launch.md#did-the-launches-survive) passed all 32 starts from rest under torque at one alignment when we used the original atomic coordinates. Letting the rotors settle in isolation first took that to **0 of 32** at the same spacing. The gears were rigid once moving in both tests. Treat results on the drawings as specific to those shapes.

The placement model trained on worked examples and then played **1,248,768 duels**. The benefit depended on the machine. Each cell below counts first proposals that passed all required tests.

| Held-out request | Base GPT-OSS | Supervised | After self-play | Solvable on grid |
| --- | ---: | ---: | ---: | ---: |
| Moving gears, 960 | 42 | 86 | **175** | 241 |
| Stationary gears, 960 | **267** | 196 | 245 | 450 |
| Bearings, 512 | 501 | **504** | 491 | 512 |

The moving-gear gain narrowed to [one more pass over 288 longer trials](docs/motion.md#what-survived-a-full-cycle). Simple rules also won several tasks. On the public Exchange questions, the [Sectors](docs/sectors.md) self-play designers scored 0.488, the unmodified model 0.333 and an engineering estimate 0.780.

The design space starts with [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). A search can remove chains, branch the supports or put a different cut on each tooth. [Explore the shapes](examples/assembly/evolution.html), [inspect an eight-carbon repair](examples/assembly/carbon-map.html) or [see why a better start can cost torque](docs/indexed-motion.md). [Results by question](RESULTS.md) includes failures, controls and changes in ranking.

## Use the v1 snapshots

Install the [1.0.0 wheel](docs/release-1.0.md#install-the-command-lines) in a fresh environment. With no additional downloads, `nanollm place first --no-xyz` replays the designer’s first mounting and checks it against 36 conditions. Run `atompile release` to list the 13 tagged editions or [replay all seven adapters](docs/release-1.0.md#replay-the-seven-adapters) on a CPU. For a new prediction, [run GPT-OSS-120B](docs/training.md#make-a-fresh-prediction) with the full model in GPU memory or load each layer’s experts as needed on Linux with CUDA.

**How does 2.27 TB become a 42.85 GB download?** Readers examined 632 million structures and retained **5.70%**, with rows from all 60 scientific collections. Moore’s CAD supplied the machine references separately. The [published tables](docs/data.md#what-occupies-the-4285-gb) keep selected records in common formats alongside new measurements, tasks and simulations. The [input list](docs/data.md#what-happened-to-the-original-files) points to the original files at their upstream hosts. Training used [a further selection](docs/data.md#which-sources-supplied-the-training-examples).

The seven tagged adapters total **453 MB** and share one base checkpoint for live inference. [Check download sizes](RELEASE.md#how-much-space-do-i-need) before fetching overlapping editions. Use [the original v1 files](RELEASE.md#recover-the-exact-v1-files) for studies that name the original manifest or `artifacts/snapshots/v1`. The [download guide](RELEASE.md) also covers licenses and later research branches.

Install the CPU tools from a checkout using [the reader instructions](docs/data.md#install-just-the-reader). Inspect the index and read one repair in under a megabyte.

```sh
atompile list --v1
atompile download repairs --table edits test --take 1 --limit-mb 1
atompile inspect artifacts/tables/repairs edits test --take 1 --columns id policy code
```

[Learn a repair rule from one training file](docs/atombench-transfer.md#learn-a-repair-rule-from-one-training-file) and submit its choices to AtomBench. The 1.69 MB training table covers 512 gears. Compare your score with GPT-OSS after self-play.

## Run a match in under a minute

These commands use Python alone and the [included decisions](examples/drive/README.md). On 72 requests the two policies pass 13 versus 9 with one attempt each, then 14 versus 15 with five attempts.

```sh
python src/nanollm/drive_game.py --split test --left self_play --right supervised --budget 1
python src/nanollm/drive_game.py --split test --left self_play --right supervised --budget 5
```

## Run the gears on your CPU

With uv and a C11 compiler, simulate the reference and edited assembly. Open `artifacts/first-pair/comparison.html` and choose **Peak force**. Use a fresh output directory for each trial.

```sh
uv run --isolated --frozen --no-dev nanollm demo artifacts/first-pair
```

## Try a gear edit

[Change the cuts and mounting](GUIDE.md#try-a-gear-edit), [choose the teeth and mounting together](GUIDE.md#choose-the-teeth-and-mounting-together) or [play a match with fresh simulations](GUIDE.md#run-the-gears-on-your-cpu). The simulator builds coordinates and bonds from constrained actions. A recorded prediction can be replayed without downloading a large model.

## Reproduce the machine data

Follow [the build and simulation steps](GUIDE.md#reproduce-the-machine-data). Keep the [CPU and CUDA environments](AGENTS.md#checks) separate. The [research design](project-design.md), [model comparison](docs/comparison.md) and [experiment log](docs/log.md) record how we chose tests and where the approximations fail. Static deflection, short launches and full rotations are different tests. None establishes manufacturability or service life.

Original code [MIT](LICENSE) · New data [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · New adapters [Apache 2.0](third_party/Apache-2.0.txt). Preserve [source licenses and attribution](NOTICE.md).
