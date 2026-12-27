# Can a language model use a simulator to repair a machine?

Give the same model two tries at improving a gear pair. In one condition it sees the outcomes of four launches before each try. In the other it gets the geometry and duty alone. After choosing a design, shift the shafts and change the initial tooth and contact diameter. **Does the machine still work?**

This is a test of inference with an existing model. The [trained GPT-OSS adapters](training.md) and the [learned designer and tester](rivals.md) are separate experiments. We use the locally available [NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#usage) without changing its weights. No generated answers are used to train another model.

## Six numbers for a repair

[The interpreter](../src/nanollm/rival/program.py) takes exactly 18 digits. Each group of three is one token with both this tokenizer and the GPT-OSS tokenizer. For example, `005000059000003000` applied to a pair with intact teeth at 82.35 Å separation, zero axial shift and register zero means the following.

| Field | Token | Effect |
| --- | --- | --- |
| Diagnosis | 005 | Closest approach relative to the interaction diameter failed |
| Driver | 000 | Use the intact S8 driver |
| Follower | 059 | Remove the two flanks and upper and lower rows from each H16 tooth, recap exposed bonds with hydrogen |
| Center distance | 000 | Leave the shaft spacing at 82.35 Å |
| Axial shift | 003 | Shift by −0.75 Å |
| Register | 000 | Keep the same starting tooth register |

Diagnosis is the most frequent first failure among the failing launches. The lowest code breaks ties. Code 000 means all four pass. An incorrect diagnosis does not block the mechanical edit. The two cuts each have 44 choices. The last three fields index increments from the [design table](../configs/rivals.json). Clip translations to the allowed range and add register modulo 16. The model can never supply a coordinate array, a program to execute or an instruction for grading.

Both conditions include the number of sites, new hydrogen caps, outer radius, inertia and cuts on each side, the mounting, installation errors, load and period. With readings the model also sees the closest initial cold forward atom pair, including its separation vector, and a table of final status, work check, transmission ratio, peak phase error, support force, clearance, work residual and delivery. Neither language-model prompt includes a target build or repair grade. The blind prompt omits the pair and the entire table.

## Decisions made before testing

The [plan](../configs/repairs.json) assigns **192 independent sessions**, 32 to each starting design in [Rivals](rivals.md). Each session has its own duty and installation. Each of five strategies gets two successive edits, no continuous mutation noise and no feedback on any other strategy. The second attempt starts from the first proposal even if it failed.

| Strategy | What determines the edit |
| --- | --- |
| `readings` | Six conditional next-token draws given geometry, duty and simulator measurements |
| `blind` | Six draws with the same field seeds given geometry and duty |
| `supervised` | Most likely value on each axis from the geometry network trained on 2,400 prior examples |
| `local` | The [local mutation probabilities](../src/nanollm/rival/policy.py) |
| `rule` | Take the nearest available increments toward mounting 5 from the six openings, using driver 000 and follower 059 |

Each proposal gets a complete turn in each direction at speed and from rest. The unchanged starting pair is always eligible. At 20 fs steps select the highest score from the three builds, preferring the earliest in a tie. The score is one half the mean and one half the minimum credited delivery over the four launches. Failed launches earn zero. Retain duplicate proposals as attempts and reuse the previous measurements when the geometry is unchanged.

Lock all five choices per session before evaluation. Test the chosen machines and the original at **5 fs**, first on the original installation and then at the same load and speed with fresh spacing, axial, contact diameter and starting tooth draws. The primary difference is `readings` minus `blind` on the latter panel. Resample complete sessions within each original geometry 8,192 times. Report the 5th and 95th percentiles. Track passes and work transfer where both pass, as well as changes from the original and the simple controls.

The two prompts differ in length and content. Any measured effect applies to the combination of contact data and simulator readings. Test results concern one family of rigid hydrocarbon gears. They do not measure experimental performance, wear, manufacturing feasibility or accuracy on new gear families.

## Local inference and replay

On a separate training example, unconstrained chat at both 1,024 and 4,096 generated tokens reached its limit without an answer. A constrained completion obtained six legal fields in 2.33 s on that example. We fixed **causal completion** for the study. Each request for one token specifies the legal IDs for that field. The next request receives the previous token as part of the prefix. The code checks both the output token and its decoded text and retokenizes the full result. This gives format validity by construction. Useful diagnosis and effective repairs still require measurement.

Use a checkout with the [contact kernels and training extra](../AGENTS.md#checks). The inference stage checks an already running local vLLM endpoint on loopback port 8000. It sends only a generated gear problem to the expected model, one request at a time when the engine reports no waiting or running requests. Check your model files against the revision in the plan. The server reports the model name and the operator supplies the revision. The program does not start or stop a server.

```sh
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/rival/repair.py fit --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 --workers 1
python scripts/rival/repair.py fit --verify
python scripts/rival/repair.py select
```

The fit stage records simulator trajectories, validated action codes, token counts and request hashes under `runs/repairs`. No free text is retained. Replay checks the prompts, actions and measurements without querying the model. Verify the printed SHA-256 of `reports/repairs-selection.json`, then use it as `SEAL`. To split testing, assign disjoint session ranges with `--offset` and `--stop`, using an exclusive upper bound.

```sh
python scripts/rival/repair.py test --sha256 "$SEAL" --workers 4
python scripts/rival/repair.py test --sha256 "$SEAL" --verify
python scripts/rival/repair.py measure --sha256 "$SEAL"
python scripts/rival/repair.py measure --sha256 "$SEAL" --verify
```

The [analysis](../src/nanollm/rival/repair_results.py) checks the commitments and reads the saved turns. Fresh sampling on a different serving stack can change the token draws, even with the same seeds.
