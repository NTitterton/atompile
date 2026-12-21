# AtomPile Preferences

Each row comes from a self-play duel between two proposed gear assemblies for the same operating window. The simulator judged them under either two or three shared conditions. `chosen` has higher robust utility than `rejected`. Ties are absent. Both designs can fail.

{{COUNTS}}

## Read a pair

From the parent folder of the downloaded snapshot, start with the default configuration. The files use [conversational preferences with an explicit prompt](https://huggingface.co/docs/trl/en/dataset_formats#preference). Use a compatible tokenizer's chat template and check that it preserves the spaces and leading zeros of the five three-digit fields.

```python
from datasets import load_dataset

dataset = load_dataset("./preferences", split="train", streaming=True)
pair = next(iter(dataset))
for column in ("prompt", "chosen", "rejected"):
    print(pair[column][0]["content"])
print(pair["chosen_utility"], pair["rejected_utility"])
```

Use the three message columns for pairwise training. The other fields are metadata. Keep the simulator's decisions out of the input. For a stricter subset, filter on `chosen_passes == challenges` and inspect the utility margin. A narrow win in a short simulation gives limited evidence of a practical advantage.

## Leagues

- `assembly` sampled the five fields separately and simulated each proposed pair. Each measurement spans two tooth pitches. Epochs are 1–4. The duel is the zero-based candidate index of the learner and the rival index is four higher. Match on `request_id`, `epoch` and `candidate` in the parent `assembly_motion` play split.
- `library` restricted the same fields to 16 complete programs. Each measurement spans three pitches. Epochs are 0–7. Join `request_id`, `epoch` and `duel` to the parent `library_games` play split, then look up both program indices in `library_motion`.
- `powered` used the same 16 programs and a steady input torque. Both shafts accelerate. The output rides on a spring. Each trial lasts four target pitches, with a warm nominal start or a cold reversed start with a mounting error. Join to `powered_games`, `powered_scores` and `powered_motion` in the play split. Epochs are 0–7.

The prompts name the tooth edits. The whole-program versions also list the legal combinations and identify the motor constraint. The two variants can prefer different programs on the same request. The original policies used structured action masks. The message format is a text rendering of their decisions.

Each program gets one quarter of its final utility from the nominal trial, one quarter from the mean of all trials and one half from the worst. `chosen_passes` and `rejected_passes` count admissible trials up to `challenges`. That count is two under steady torque and three elsewhere. `policy_won` is true when the learner supplied the chosen design. `payoff` is the winner’s positive match return, equal to 0.5 plus 0.5 times the hyperbolic tangent of three times the utility gap.

`id` names one encounter. Repeated encounters remain in the data. `pair_id` groups an unordered pair within one league request, regardless of winner. To give each observed strict pair the same weight within its request, weight an encounter by the reciprocal of its pair frequency times the reciprocal of the number of distinct strict pairs on that request. This assigns total weight one to each represented request. Different assembly epochs draw different disturbances. The two library variants each reuse their own panel per request. `group` names the ordered gear family. The leagues can share requests. Never create a test split by sampling individual rows. The parent contains dedicated validation and test windows.

## Limits and provenance

All runs use rigid hydrocarbon rotors. In `powered` the output axis can translate under load. The other two configurations hold both axes fixed. Outcomes depend on the load model, support limits and measurement duration. The data only describe comparisons the league sampled. They cannot certify a new structure or predict synthesis. All training pairs derive from play data. The original RL updates used signed rewards. These messages were prepared later for offline training.

Parent manifest SHA-256 `{{PARENT}}`. See `provenance/edition.json` for exact source digests, tie counts and repeated comparison counts. The designs derive from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Retain `provenance/Diamond_Machine_Parts.LICENSE` and the upstream credit.
