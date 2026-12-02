# Grounded or not

Given a reference document and an AI answer, say which claims in the answer the document supports.
Pure Python 3 standard library, no network, no API.

## Run it

```bash
python3 grounded.py                  # runs the 6 bundled example cases (cases.json) and prints the verdicts
python3 -m unittest -v               # 12 tests
python3 grounded.py -r policy.txt -a answer.txt -q "Can I return an item?"   # your own files; add --json for JSON
```

## What it does

Each claim in the answer gets one verdict:

| Verdict | Meaning |
|---|---|
| `SUPPORTED` | essentially all key terms (and numbers) appear in one reference clause |
| `PARTIAL` | part of the claim is in the reference, part is not |
| `UNSUPPORTED` | the reference does not say it |
| `CONTRADICTED` | the reference says something conflicting (different number, or opposite polarity) |
| `OFF_TOPIC` | shares almost no vocabulary with the reference |
| `NON_CLAIM` | greetings, questions, filler; ignored in the summary |

Method: split answer and reference into clauses, match each claim to its best reference clause by weighted
word overlap (light stemming, stopwords out, numbers weighted double), then apply the two checks that overlap
alone gets wrong: **number conflicts** ("60 days" vs "30 days") and **negation flips** ("refundable" vs
"non-refundable"). Output includes the matching reference clause as evidence and a plain-English reason.

Stretch goals included: contradiction and off-topic verdicts, and **missing-fact detection**. Pass a question
and the checker lists requirement-like reference clauses (numbers, conditions, exceptions) that are relevant to
the question but not covered by the answer. Without a question it returns none, because "relevant" is a guess
without one and the output was mostly noise when I tried it.

## Example cases (`cases.json`, reference is `policy.txt`)

1. **Supported**: two claims lifted accurately from the policy.
2. **Not supported**: invented gift wrapping and a tote bag.
3. **In between**: one real claim plus one invented one (overall `MIXED`).
4. **Contradicts**: "within 3 business days" and "gift cards can be returned".
5. **Off topic**: weather in Paris.
6. **Omission**: a true answer that leaves out "items must be unused and in original packaging".

## Where it gets it wrong

I ran these against `policy.txt` to see; they are real outputs, not guesses.

| Answer | Got | Should be | Why |
|---|---|---|---|
| "Refunds are issued within 24 hours." | UNSUPPORTED | CONTRADICTED | unit is "hours" vs "days", so no shared unit to compare |
| "Refunds arrive in 6 business days." | CONTRADICTED | SUPPORTED | "5-7" is read as two separate numbers, not a range |
| "Sale items can be refunded." | PARTIAL | CONTRADICTED | "...exchanged but not refunded" is split at "but", so "not refunded" loses its subject |
| "You can return items after 30 days." | PARTIAL | CONTRADICTED | "after" vs "within" is a temporal relation; the checker only compares words and numbers |
| "You'll get your money back for returns within 30 days." | PARTIAL | SUPPORTED | "money back" is a paraphrase of "refund"; no synonym knowledge beyond a tiny map |

Structural limits: it checks word overlap, not meaning, so it cannot do multi-sentence reasoning
(a claim that needs two reference clauses combined) and it will be fooled by a confident answer that reuses the
policy's vocabulary while changing who/when/whether. The thresholds (`SUPPORT_AT` etc.) were tuned on these
few cases, so treat them as untested beyond them. I raised `SUPPORT_AT` from 0.75 to 0.9 after the probes above
showed "phone support is available on weekends" passing as SUPPORTED.

## One thing I'd change

Replace the matcher with a small entailment model behind the same interface, and keep this deterministic
version as the baseline and as a fast first pass. The five failures above are all meaning problems that
overlap can't fix. Before doing that I would build a labeled set of ~100 (policy, answer, verdict) rows so the
two approaches can be compared on numbers instead of on my hand-picked cases.
