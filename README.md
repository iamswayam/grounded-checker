# Grounded or not

A small, deterministic checker for comparing claims in an AI answer with a reference document. It uses Python's standard library only; it makes no network or API calls. Each extracted answer clause gets a verdict, a matching reference clause when available, and a short reason.

## Run it

```bash
python grounded.py                  # print the bundled examples
python -m unittest -v               # run the tests
python grounded.py -r policy.txt -a answer.txt -q "Can I return an item?"
python grounded.py -r policy.txt -a answer.txt --json
```

Use `-a -` to read the answer from standard input. The question is optional; it enables the separate omission check.

## How verdicts are determined

The checker splits text into sentences and clauses, removes common filler words, applies light stemming, and compares content words against reference clauses. Numbers receive extra weight. A few narrow checks handle numeric ranges, conflicting numeric values, negation, the explicit scope expansion from a US-only policy to “all” customers, simple contact-role reversal, and `within`/`after` reversals. Results are deterministic heuristics, not a semantic entailment guarantee.

| Verdict | Meaning |
|---|---|
| `SUPPORTED` | The reference supports the answer's claim based on the matched clause and checks. |
| `PARTIAL` | Some claim content is supported, but an asserted detail or broader scope is not established. |
| `UNSUPPORTED` | The reference does not establish the claim. |
| `CONTRADICTED` | A checked fact conflicts with the reference, such as an out-of-range number, opposite polarity, or reversed time relation. |
| `OFF_TOPIC` | The claim shares almost no content words with the reference. |
| `NON_CLAIM` | The text appears to be a question, greeting, or filler rather than a factual claim. |

Omission detection is separate from claim verdicts. With a question, the checker flags some relevant requirement-like clauses the answer did not cover. A supported but incomplete answer remains `SUPPORTED`; omitted facts appear in the separate omissions list.

## Examples and tests

`cases.json` uses `policy.txt` for the bundled supported, unsupported, mixed-answer, contradiction, off-topic, and omission examples. It also includes a separate-reference `PARTIAL` example: the policy supports free return shipping for US customers, while the answer claims that all customers receive it.

The tests cover those examples; values inside and outside a numeric range; ordinary numeric mismatches; explicit scope broadening and a narrower supported scope; omission reporting; negation with a contrastive clause; a simple reversed subject/object pair; temporal reversal; and basic off-topic and non-claim handling.

## Known limitations

- Matching is mostly lexical. Paraphrases such as “get their money back” for “receive a refund” may be missed.
- The contact-role check handles a simple “X can contact Y” pattern only. Other verbs, sentence shapes, passive voice, and more complex grammatical roles can still be misclassified.
- The temporal rule only recognizes a narrow `within`/`after` conflict. It does not reason about dates, durations expressed in different units, or other time relations.
- Clause splitting and word overlap do not reliably preserve every subject, condition, exception, or relationship. The checker cannot combine evidence across clauses, and its omission detector is a heuristic.
- The thresholds and rules have only a small hand-written test set; passing those tests does not establish broad accuracy.

## One future improvement

Build a small, varied, manually labeled set of policy and answer pairs, then use it to find false positives and false negatives before adding more rules. That would make any next change measurable while keeping the checker explainable and dependency-free.
