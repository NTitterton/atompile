---
base_model: openai/gpt-oss-120b
language:
- en
datasets:
- nicktitterton/atompile
tags:
- gpt-oss
- reinforcement-learning
- materials-science
- safetensors
---

# Tooth and mounting policies for an eight-tooth driver and a 16-tooth follower

Two sets of small policy networks choose **which atoms to remove from a hydrocarbon gear and where to install the gears**. They consume a frozen [GPT-OSS-120B](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a) observation and a menu of eight proposed assemblies. They emit probabilities over the designs and, separately, four stress conditions. An option can leave both gears intact.

## Try the suggested edits

Install the core package from the [AtomPile checkout](https://github.com/NTitterton/atompile). It includes the placement network and 320 observations from the 120B model. The fetch command checks the approximate motion table in a checkout or downloads it once for a wheel install. These files use nanoLLM's [NumPy policy reader](https://github.com/NTitterton/atompile/blob/main/src/nanollm/gears/joint_picker.py). They operate downstream of the transformer. They do not modify the transformer weights or use a PEFT configuration.

```sh
nanollm joint fetch --table-only
hf download nicktitterton/nanollm --revision joint-head --local-dir joint-policies
nanollm joint choose --weights joint-policies --index 1
nanollm joint choose --weights joint-policies --index 1 --library matched --policy direct
nanollm joint simulate runs/try-joint --weights joint-policies --index 1 --draw 480
```

The last command also needs a C11 compiler. It independently simulates the selection and the intact baseline, writing both starting poses if they seat. The [decision example](example.json) fixes the expected program and the three-character placement code for each method on the first training request. The chosen code maps into the spacing, axial range and tooth indices printed in that request.

```python
from nanollm.gears.joint_agent import Agent, selection

agent = Agent.open(library="suggested", weights="joint-policies")
record = agent.decisions(index=1)
choice = selection(record, "league")
print(choice["program"], choice["code"], choice["atoms"])
print(record["stress"]["tester"])
```

## How the policies work

The language model saw an intact S8–H16 pair. Its 2,880-channel state stays fixed across cuts. A previously trained placement policy uses that state and a new forecast of the motion for each cut to choose from 75 positions. Each final designer receives those eight proposed assemblies. It cannot move a proposed mounting again. The tester sees the same menu before either player acts.

- `joint-suggested.safetensors` uses one intact pair and seven cuts based on earlier assembly-adapter rankings. `joint-matched.safetensors` replaces those cuts with seven seeded controls matched by which part changes. Both files contain three independently trained seeds per role.
- The supervised policy imitates the highest-scoring proposal. Its two continuations learn directly against the worst condition or through sampled self-play with a learning tester. A fourth designer and its tester omit the language state at the second stage. `league` averages the self-play designer probabilities over the three seeds. The separate tester probabilities predict stress choices in the game.
- The [architecture record](architecture.json) gives the per-role dimensions, feature names, placement weights, trial order, menu assignments and measured results. [Training records](training.json) include the validation history and the selected steps per role. [Replay checks](replay.json) compare every submitted decision to the registered choices.

Use the [joint design game](https://huggingface.co/datasets/nicktitterton/atompile/tree/joint-design) for training and evaluation. There are 160 training, 48 validation and 112 test requests. The score is half the average credited fraction of delivered work plus half its minimum over four simulated conditions. A failed launch contributes zero. Model probabilities are selection probabilities. Simulate an installation before treating its expected performance as measured.

## What worked on the reserved installations?

Among the seven earlier GPT-OSS suggestions, the joint policy always kept the S8 driver intact. It chose cut 059 on H16 in 97 requests and 060 in the other 15. On 112 reserved requests it passed 149 of 448 launches, with 10 requests passing all four. The intact assembly passed 16 launches and no complete request. The mean score rose from 0.00936 to 0.12137. The 90% paired interval for the change was 0.09581 to 0.12933.

The simplest strong control used cut 059 for every request and still chose a mounting per request. It passed **154 launches** and the same number of complete requests, scoring 0.12262. Direct reward and the final selector without the extra GPT-OSS observation chose exactly the same assemblies as self-play. The evidence favors access to better teeth. It gives no measurable advantage to the learned opponent in this comparison. Halving the time step changed 16 of 1,180 pass flags across the refinement panel. See [results and controls](https://github.com/NTitterton/atompile/blob/main/docs/joint-design.md#what-changed-on-the-112-reserved-requests).

## Scope

These policies were evaluated on new installation errors for a **single pair** of original rotors. Earlier studies already used the text of these requests for intact gears. The simulation holds the parts rigid and prescribes input speed. It does not address thermal lifetime, fabrication, electronic structure or behavior under a bounded motor. New placement requests need a fresh forward pass through the original language model. See [methods and limitations](https://github.com/NTitterton/atompile/blob/main/docs/joint-design.md).

The original drawings come from Tom Moore's [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Retain the [CAD notice](https://github.com/NTitterton/atompile/blob/main/third_party/Diamond_Machine_Parts.LICENSE). The OpenAI base model retains its [original terms](https://huggingface.co/openai/gpt-oss-120b/blob/main/LICENSE).
