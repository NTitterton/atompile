# Working on nanoLLM

Start with [the overview](README.md), [study index](docs/INDEX.md), [research design](project-design.md) and [experiment log](docs/log.md). Use UTC dates for new entries. Keep the log chronological and distinguish an observed result from an experiment we intend to run.

## Priorities

1. Make **AtomPile** a versioned, independently useful collection of atomistic data. Keep the input index, verified bytes, filtered training examples and held-out benchmarks distinct.
2. Train a large language model to emit machine geometry and edit it in response to physics. A small local ranker and a text parser are baselines.
3. Test real design objectives in an environment where competitors can find failures. Report failed, invalid and uncertain cases. Separate force-field scores, independent model checks, DFT and experiments.

## Working tree

- The restart lives on `atompile`. The older work is reachable through `archive/lammps-v0.2` and the original local `main`. The ignored `.legacy/` contains earlier working files. Never incorporate those scraped corpora or adapters into AtomPile implicitly.
- Keep downloads, caches, run state, private logs and credentials out of Git. Store public benchmark summaries in `reports/`. Keep generated datasets and full release candidates under `artifacts/`.
- `sources/catalog.json` and `sources/objects.csv` pin provenance. Review upstream license, citation and split changes before accepting a refreshed lock. Retain third-party notices. Do not run downloaded scripts, unpickle raw data or pass generated code to a simulator.
- Use explicit byte limits, resumable downloads and disk reserves. The shared Spark is a data and compute host. Isolate project environments, leave unrelated processes alone and avoid storing any service keys on the Spark.

## Keep the Mac available

The Mac is also a daily workstation. Run model work, simulations, large exports and full test suites on the DGX Spark by default. Use the Mac for editing, SSH, small checks and authenticated publication. Keep local checks serial and short. When a local step needs more than a quick check, use background scheduling and one worker with single-threaded numerical libraries. Avoid overlapping local jobs. Leave the desktop usable throughout a run.

Prefer the Spark for nanoLLM work whenever possible. Leave vLLM stopped on the project Spark, including between runs. If the host is shared with an active inference service again, use the service guard for compatible GPU jobs. Preserve the project disk and memory reserves. Record where a result was measured and where it was replayed. A second process on one host is a repeat on that host.

## Checks

```sh
uv sync --frozen --extra hub --extra train --extra rl --extra ase
. .venv/bin/activate
sh scripts/build-contacts.sh
ruff check src tests scripts
ruff format --check src tests scripts
pytest -q
atompile list
```

For simulator changes, run the LAMMPS integration tests with the pinned potentials. Record all units, boundary conditions, fidelity, source revisions, grouping keys, seeds, failed runs and actual costs. Validate on unseen geometries. Preserve final test sets for prospective measurement. Group whole trajectories and related designs when splitting.

Keep the two training environments separate. The checkout's uv lock uses CPU Torch on Linux. The Spark's CUDA environment needs a compatible CUDA Torch wheel, Transformers, Triton and Python development headers. Do not run a default uv sync over that environment. Run only one full checkpoint at a time. Feature receipts include the encoding source digest. Changing the encoder requires a fresh cache. Use [the comparison protocol](docs/comparison.md) before modifying any selection metric.

### Which native code do I need?

| Work | Build | Kernels |
| --- | --- | --- |
| Contact grids, bearings and transmissions in a checkout | `sh scripts/build-contacts.sh` | `contact_checked.c` includes `contact.c`. Also builds `pairs`, `trajectory`, `chain`, `torque`, `radial`, `coupled`, `governor` and `free_idler` |
| Optional rigid trajectory approximation | `sh scripts/build-surrogate.sh` | `gears/surrogate.c` |
| Fast turns, bevel gears and interactive motor control | Temporary build on first use | `fast_turn`, `right_angle`, `motor` and `interactive` |
| Portable demos and matches | Temporary build in `demo.kernels` | Contact and trajectory kernels plus `coupled` for motor runs or `torque` for `nanollm steady` and `nanollm drives` |
| Sparse neural force check | Temporary build in `neural_contract.library` | CPU feature sums and first derivatives in `neural_contract.c` |
| Flexible gear and nanotube studies | [LAMMPS build and potential](docs/bevel-flex.md#reproduce-the-comparison) | External engine. Set `NANOLLM_LMP` and `NANOLLM_CH` for a nondefault installation |

Use a C11 compiler. Build in a fresh checkout when another experiment is using the installed libraries. Use the Python interfaces for array and unit validation. The original numerical source `gears/contact.c` is pinned in earlier measurements. Compile the checked entry point for new work. `pytest -q tests/test_kernel_bounds.py` builds both in isolation and compares their valid outputs.

## Costs and publication

The first experiment has a total ceiling of $200, including a model comparison capped at $15, with a target spend of $100–150. Recover the same run ledger on restart. Do not treat the ceiling as a spending target or start duplicate chargeable jobs. Keep unpublished weights and corpus shards private until release is requested. Confirm redistribution terms and the author's preferred license before preparing a public upload.
