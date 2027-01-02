# nanoLLM

**Can a language model design a lighter machine, atom by atom, and still make it turn?** We train GPT-OSS-120B to choose mountings and edit hydrocarbon gears. In self-play a second policy looks for a load or a starting position that breaks the design. AtomBench compares their choices with the original model, physical estimates and search.

[**1.0.0 guide**](docs/release-1.0.md) · [Downloads](https://github.com/NTitterton/atompile/releases/tag/v1.0.0) · [Open the 3D gallery](site/README.md) · [See the studies](examples/assembly/README.md) · [Run a benchmark](docs/atombench.md) · [Get AtomPile](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0) · [Get the adapters](docs/release-1.0.md#read-the-release-record) · [Study index](docs/INDEX.md)

[![A blue eight-tooth gear meshes with a larger orange gear. Thin branching supports connect the hub to a hollow rim. The scale bar is two nanometres.](examples/assembly/compact-cd.png)](docs/balanced-rim.md#one-repair-clears-both-limits)

*Restoring two carbon chains produced the lightest passing control in a [68-drawing static test](docs/balanced-rim.md), at 112,412.754 Da. It passed only [21 of 64 starts](docs/compact-drive.md) at its better spacing. All results here are simulations.*

## Try it

[Download the gallery](https://github.com/NTitterton/atompile/releases/download/v1.0.0/gallery.zip) and open `index.html` after extracting the ZIP. The browser runs it offline. Or open [the project site](site/index.html) from a local copy. Rotate 28 pairs, compare three equal-mass edits, cut through a wheel or [play a recorded launch](site/README.md#read-a-launch). Pause to inspect a failed start. Download the atoms, bonds, motion samples and test results. To share just the site, [build an offline ZIP](site/README.md#build-a-portable-copy).

[**Download the 89-page gallery**](https://github.com/NTitterton/atompile/releases/download/gallery-guide-20270102/gallery.zip) (106.95 MB). Extract the folder and open `index.html`. Open the guide to search the other 88 pages. Try the six changes in any order, compare 13 lighter designs or play the benchmark. [Verify the download](https://github.com/NTitterton/atompile/releases/download/gallery-guide-20270102/SHA256SUMS).

[**Download the December 31 preview**](https://github.com/NTitterton/atompile/releases/download/gallery-cuts-20261231/gallery.zip) and open `cuts.html` to [cut weight from a wheel](docs/gallery-cuts.md). Compare the 11 original nominations under eight loads and export any of the 207 balanced drawings. Open `deflection.html` to [follow a single carbon](site/README.md#follow-a-single-carbon). Open `alignment.html` to change the starting angle and compare 448 launches on two pairs. Try [position 4 on Move 42](site/README.md#try-half-a-degree). The teeth can get too close even when the force on the shafts stays below the limit.

[Search the lab](site/README.md#search-the-lab) in a checkout or a fresh gallery build. Open `explore.html` to find a machine or experiment among 88 pages. Try a nanotube bearing, a 4:1 reducer or an atomic transmission on crossed shafts.

In a checkout or a fresh build, [find the only cut that passed all eight loads](docs/gallery-cuts.md#find-the-wheel-that-passed). You can compare all 207 balanced wheels and save all 1,656 tests as a CSV. The lightest group still misses both signs on one diameter.

[Repair a gear in 128 tests](site/README.md#one-more-start) or watch how eleven teams tackle the same 2,048 drawings. Save your play log, an image or the atoms of the edited wheel.

[Change the brake on four wheels](site/README.md#under-load) and see which starts survive. Compare the tooth tips atom by atom and download all 5,120 measurements.

[Play Two Cuts](site/README.md#two-cuts-five-brakes) in a local checkout or a fresh gallery build. Choose the tip atoms on two teeth, compare 16 openings and export your answers for the [Two Cuts validator](examples/benchmark/README.md#two-cuts). The editor is a later addition to the 1.0 gallery. Then [compare your answers](site/README.md#compare-your-cuts) with GPT-OSS under all five loads. [Inspect one worked example](site/README.md#which-cut-wins) or open your own simulation in the gallery. [Replay eight moves](site/README.md#replay-eight-moves) to see how the same designers handle a whole gear.

[Download AtomBench](https://github.com/NTitterton/atompile/releases/download/v1.0.0/atombench.pyz) or build it with the first command below. With Python 3.11–3.13 and the standard library you can read a question, score a recorded player and verify the archive.

```sh
python scripts/build_atombench.py atombench.pyz
python atombench.pyz show output.000
python atombench.pyz replay base
python atombench.pyz verify
```

[Two cuts, one bridge](site/README.md#two-cuts-one-bridge) follows 4,760 carbon edits in four gears. Try an edit, inspect both cuts and see which proposals survived the loads. You can save the complete route, atoms and measurements in one file. [How light can it go?](site/README.md#how-light-can-it-go) follows another 3,395 proposals at three lower masses and compares the model choices with the measurements.

[A wheel evolves](site/README.md#a-wheel-evolves) traces 3,072 carbon exchanges. Select a route to see how the supports changed through successive generations. Each visit has an image and coordinate export in `site/lineages.html`.

[Six cuts, two bridges](site/README.md#six-cuts-two-bridges) shows the 30 gear proposals across three mass budgets. Compare elastic estimates with force tests and download the drawings or images in `site/bridges.html`.

[Where should the carbon go?](site/README.md#where-should-the-carbon-go) Try 80 pairs of equal-mass repairs in `site/repairs.html`. Compare your picks with GPT-OSS, light up the carbons carrying the load and save any of the 640 assemblies.

[Compare four gears on the same shafts](site/README.md#compare-four-gears-on-the-same-shafts). Open `site/mounts.html` from the checkout. Try 39 placements, swap the driven gear, inspect a failed start and save the atoms at release.

In a local checkout, [follow one tooth after release](site/README.md#follow-one-tooth-after-release). Rotate the wheel, select an atom and trace its bonds. Five load paths share the same starting coordinates.

The [current gallery](site/README.md#try-an-atombench-exercise) also includes AtomBench practice and measured replays. Compare GPT-OSS and Inkling on nine events, choose the first load to test, trade carbon paths at fixed mass or inspect how reordering answers affects GPT-OSS.

Try the [browser questions](examples/benchmark/README.md#try-it-yourself) or [run your own model](docs/atombench.md#run-your-model). Open the HTML examples from a local copy. The public practice track has **384 questions across seven events**, including torque under a mass limit, the lightest compliant pair, sizing, startup and repair. The two [transfer studies](docs/atombench-transfer.md) add 96 changes to the interior and 128 launch repairs. All **608 problems** have [question files without answers](docs/atombench-data.md). Each event keeps its own units and baselines.

Two follow-ups run from the current checkout. Try [512 new launch repairs](docs/neighbor-repairs.md#play-the-512-follow-up-questions) or [2,048 Preserve questions](docs/protected-starts.md#try-the-preserve-questions). In Preserve, improving one start only earns a point if every previous success still works. Both offer a local grader and answer-free prompts.

| Product | What you get | Start here |
| --- | --- | --- |
| **AtomPile** | 36,028,913 atomistic frames, forces, training questions, design programs and measured trials | [Read one table](GUIDE.md#explore-atompile-offline) · [Data guide](docs/data.md) |
| **nanoLLM** | GPT-OSS-120B adapters, saved decisions and optimizer records | [Try one placement](docs/training.md#try-the-placement-model) · [Choose a model](docs/training.md) · [Replay on CPU](docs/full-turns.md#replay-gpt-oss-on-a-cpu) |
| **Environment** | Simulated gears and bearings, duels, edit budgets and fixed opponents | [Python, Gymnasium and PettingZoo](examples/drive/README.md#gymnasium-and-pettingzoo) |
| **AtomBench** | Offline questions, graders, human practice and model comparisons | [CLI and scoring](docs/atombench.md) · [Only the prompts](docs/atombench-data.md) · [Recorded scores](docs/machine-practice.md#what-did-the-models-get-right) |

## What worked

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
