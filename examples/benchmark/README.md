# Try the machine questions

[Original questions](questions.jsonl) · [Reordered questions](rotated.jsonl) · [What counts in each event](../../docs/machine-practice.md)

Play the designer. Read each prompt independently. Choose one displayed letter A through F. The six letters are local to a question. You may change your answer between different questions. Keep each set of answers separate and make only one attempt per prompt, without tools, additional examples, or feedback between attempts.

The first file has 384 questions. A second file gives 288 of them with the same options in a different order. The forecast categories stay fixed and have no second copy. A letter can correspond to a different physical action in the second file.

Save one JSON object per line. The following lines demonstrate the format with arbitrary answers.

```jsonl
{"id":"output.000","answer":"A"}
{"id":"forecast.000","answer":"E","probability":0.3}
```

Only a forecast may include a probability. It gives the chance of **passing**, regardless of the letter selected. Without it, A implies a chance of one and every other choice implies zero. Missing and invalid submissions earn no credit. Make your choices on the original file before looking at the other order. The full answer key and standalone scoring instructions will follow the remaining simulation checks.

The source drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Keep the [original notice](../../third_party/Diamond_Machine_Parts.LICENSE). The new practice questions are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
