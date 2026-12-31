# Does the answer depend on its letter?

On the 96 [Forecast questions](machine-practice.md#recognizing-a-failure), 72 simulated launches passed and 24 failed. Every GPT-OSS player predicted a failure on every question. A successful launch was always called A. What happens if we let every possible status take that position once?

The [plan](../configs/six-orders.json) asks whether **the base model gets above 50% balanced accuracy** after averaging the six orders. Pass recall and failure recall count equally. The chosen status still has to win against the other five. We also check the six-way accuracy and probability error. These are familiar, public questions.

## Let each option appear once under each letter

Start with the 384 original prompts. Rotate just the six answer rows. In the second prompt, move the A row to the end and relabel the choices A through F. Keep going until each option has been first once. Keep the question, measurements, units and instructions untouched. Where a prompt includes separate results for a draft, keep them in place. For the six events with an existing second presentation, advancing three rows must recover that entire prompt byte for byte.

For a particular design, look up the model score of the letter attached to it in each prompt. Take the mean of those six scores. Choose the design with the highest mean. If two designs tie, use their order in the original prompt and record the tie. A fixed preference for an answer letter adds the same amount to each design’s mean, so it cancels. A preference that depends on neighboring options or on the text can remain.

Use the same rule for the six statuses. For example, the probability assigned to passing is the softmax probability of the first original option after pooling. In a single prompt, use the probability of whichever letter means a pass in that prompt.

## Compare equal questions and disclose the cost

The [original evaluation](machine-practice.md#the-28-players) supplies the base model and three families of nine adapters each. Every player sees each prompt in isolation with a batch size of one. We will repeat all six presentations, including the old prompts, and check every old logit. A second traversal visits the three groups of orders in reverse. Keep the prompts and scores separate from the answer key until both traversals agree.

For each event, report the result of pooling and the score for each single order. A separate comparison with the mean of the individual grades asks whether combining six readings helped more than picking an order at random. Check how often the same letter won all six times and how often the same physical option won. Here “same” means the same row in the original list. Two different choices can lead to the same installed machine.

This method takes **six model calls per decision** and no simulator calls. The official practice results stay fixed. This is a study of presentation effects on known cases. It does not test transfer to new machines.
