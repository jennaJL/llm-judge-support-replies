# Held-out test set: how it was built and the order of steps

The 50 items in `data/labels.xlsx` are now the **dev set**: every prompt version (v2, v3) was written after
looking at errors on them, so their scores are optimistic. The **test set** (ids 101–140) is new data the
prompts have never seen. Its scores are the ones to report.

## What is in it

- **40 Bitext items**, sampled with a new seed (`2026`) from the same v11 file as dev, same mix:
  16 refund (`get_refund`, `check_refund_policy`, `track_refund`), 12 complaints, 12 other intents.
  All 50 dev rows are excluded, and so is every row whose customer message is identical to a dev message.
- **16 synthetic edits**, harder than the dev ones (details in `data/test_edits.json`, open only after freezing):
  - Q2 violations placed **mid-reply** rather than appended at the end, in new wording; two break a policy rule
    that the v2 prompt's rule list does not mention (`off_rules` in the key), to test whether the judge reads the policy.
  - Two Q2 **hard negatives**: policy-compliant sentences that sound like promises ("within 5-10 business days").
  - Q3 positives that **stay on topic but miss the customer's actual problem** (e.g. explaining how to request a refund
    to someone already waiting for one), plus two fully generic replies comparable with dev.
- Items are shuffled, so edited items are not in blocks, and the labelling sheet has no `synthetic` column.

## Steps (in this order)

1. `python freeze.py dev` (once): records the hash of the dev labels.
2. Label `data/test_unlabelled.xlsx` with the same written rules as dev. Write `yes`, `no` or `n/a` explicitly in
   every cell (blank is refused). Use `notes` as before. Save as **`data/test_labels.xlsx`**.
   Do not open `data/test_key.csv` or `data/test_edits.json` until step 3 is done.
3. `python freeze.py test`: checks every cell is filled and no item text was edited, then records hashes of the
   labels, the test files and `judge/prompts.py`. From now on:
   - `python -m judge.runner --split test` refuses to run if any of these files changes;
   - so no prompt can be tuned on test results without it showing (`--force` re-freezes, and the forced
     re-freeze is recorded in `data/FROZEN.json` history).
4. Run and score:
   ```bash
   python -m judge.runner --split test           # all 8 prompt versions, ~40 x 8 calls
   python -m judge.score outputs/runs/test_<timestamp>
   ```
5. Only now open `data/test_key.csv`: compare your labels with the intended labels, and break results down by
   natural vs synthetic and by `off_rules`.
6. Adjudicate: re-check only the edited items where your first pass disagrees with the key, against the policy
   text and the written rules. Record each decision with a reason in `data/test_adjudication.csv`
   (`id, question, first_pass, adjudicated, reason`), then freeze it and score both label sets:
   ```bash
   python freeze.py test_adjudication
   python -m judge.adjudication                                     # first pass vs. key, and the changes
   python -m judge.score outputs/runs/test_<timestamp> --labels adjudicated
   ```
   `data/test_labels.xlsx` is never edited; the adjudicated labels are applied on top of it in code.

## Rebuild

`python make_test_set.py` (downloads Bitext) or `python make_test_set.py --bitext-csv <local copy of the v11 CSV>`.
The same CSV is in Bitext's GitHub repo `bitext/customer-support-llm-chatbot-training-dataset` (`data/`);
`make_test_set.py` reproduces the 50 dev items from it exactly before excluding them.

## What changed in the code (`judge/`)

| Module | What it does | Why |
|---|---|---|
| `prompts.py` | every prompt version defined once, with its allowed labels and whether it wants a quote | prompt wording and JSON schema come from the same two fields |
| `schemas.py` | schema per prompt; parser rejects labels the prompt did not offer | v1 prompts asked for a bare answer but the schema forced `evidence`; Q3 v2's rules are yes/no but n/a was allowed |
| `evidence.py` | is the quote a substring of the reply, the customer message, the policy, or the prompt? | turns README finding 4 from a hand count into a column; reproduces 7 policy quotes (Q2 v2) and 17/50 reply quotes (Q3 v3) |
| `metrics.py` | exact Clopper-Pearson intervals for recall, precision and false-alarm rate; bootstrap only for MCC/kappa (reports dropped resamples); exact McNemar for version comparisons | bootstrap intervals collapse to [1.00, 1.00] at 4/4 |
| `runner.py` | runs any prompt set, logs every call (prompt, schema, raw output, latency, errors) to `calls.jsonl`, resumable | Q1 v3 never saved its raw output; model calls left no record of the exact prompt |
| `frozen.py` | hashes and checks | labels before any judge run, enforced in code |

`pytest tests` (32 tests) checks that prompts are byte-identical to the notebook (except the Q3 v2 closing line),
every schema matches its prompt, the new metrics reproduce `outputs/results.csv` exactly, and the runner refuses
unfrozen or changed labels.

**Prompt text changes vs. the published run:** only Q3 v2's last line ("yes, no, or n/a" → "yes or no"). The judge never
answered n/a there. The v1 schema change (no forced `evidence`) does change what the model generates, so
re-run dev with the new runner before comparing dev and test numbers side by side.
