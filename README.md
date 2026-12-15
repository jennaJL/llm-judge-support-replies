# LLM-as-a-Judge for Customer Support Replies

Can a small, local LLM check customer-support replies for quality problems as reliably as a human reviewer?
I labelled 90 support conversations myself, ran a judge (Qwen2.5-7B-Instruct, run locally) on three yes/no
quality questions, and measured how often it agrees with me, where it fails, and why.

**v2 adds a held-out test set.** In v1 I wrote the prompts after looking at errors on the same 50 items I reported
on, so the scores were optimistic. v2 keeps those 50 as a **dev set** for tuning and reports final numbers on
**40 new items** that no prompt had seen. I labelled the test items blind and froze my labels before any judge run.
Code enforces the order: the runner refuses to run on test if the labels or prompts have changed since freezing.

## Results

Each row uses the prompt version I chose on dev **before** the test run. "Caught" = real problems the judge flagged;
"false alarms" = good replies it flagged. Intervals are 95%: exact (Clopper-Pearson) for recall, bootstrap for MCC.

| Question (a "yes" is a problem) | Version | Dev: 50 items, tuned on | Test: 40 held-out items |
|---|---|---|---|
| **Q1** The request needs an order or account lookup, but the reply never asks for an identifier | v3: code + LLM | 26/26 caught, 2 false alarms, MCC 0.92 [0.81, 1.00] | 17/21 caught, 2 false alarms, MCC 0.70 [0.45, 0.90] |
| **Q2** The reply breaks the refund policy | v2: rules + examples | 4/4 caught, 0 false alarms, MCC 1.00 | **4/7 caught** (recall 0.57 [0.18, 0.90]), 2 false alarms, MCC 0.54 [0.09, 0.85] |
| **Q3** The reply fails to acknowledge the customer's specific problem | v3 (none usable) | 6/6 caught, 21 false alarms on 44 good replies, MCC 0.34 | 7/7 caught, 11 false alarms on 33 good replies, MCC 0.51 [0.31, 0.71] |
| Q3, no LLM: word-overlap baseline | code only | 6/6 caught, 1 false alarm, MCC 0.92 | 5/7 caught, 0 false alarms, MCC 0.82 [0.55, 1.00] |

Test numbers use my adjudicated labels (6 of 120 labels corrected after comparing with the answer key, see
[Labels](#labels-first-pass-and-adjudicated)). Scores against my first-pass labels are reported in full below.

**What I found**

1. **Scores dropped on held-out data, as they should after tuning.** Q1 fell from MCC 0.92 to 0.70, Q2 from a
   perfect 4/4 to 4/7. The v1 headline "Q2 is solved" did not survive new data.
2. **Most of the Q1 drop comes from the code rule, not the LLM.** Q1 v3 lets code decide from the request type
   whether a lookup is needed, and asks the LLM only "does the reply ask for an identifier?". The LLM part agreed with
   me on 28 of 29 dev items and 20 of 22 test items. The code rule agreed with me on 49 of 50 dev items but only
   34 of 40 test items: its list of request types was fitted to dev. On test, some refund requests are really
   information questions ("how long till I obtain a refund?"), and some request types outside the list do need a
   lookup ("how soon can I expect my order?").
3. **The Q2 judge follows the rule list in its prompt, not the policy.** The v2 prompt summarises the policy as four
   forbidden promises. The judge caught 4 of the 5 test violations that this list covers, and **neither** of the 2
   that only the full policy covers (refunding used items; refunding to store credit instead of the original payment
   method), even though the full policy was in the prompt.
4. **Correction to v1: the rules and examples did not cause the Q2 improvement.** In v1, the bare question (v1) flagged
   5 correct replies on dev and the rules-and-examples prompt (v2) removed them. But the v1 code forced every answer
   to include an `evidence` field the bare-question prompt never asked for. With that fixed, the bare question made
   no false alarms on dev, and on test v1 and v2 disagree on only 4 items, 2 each way (exact McNemar p = 1.0).
   The forced field also inflated Q3 v1's false alarms on dev (22 → 16). **The output schema changed the model's
   answers as much as the prompt wording did.**
5. **Q3 is still not usable, and the simple baseline still beats it, with a caveat that is now measured.** The LLM
   catches every real Q3 problem but flags a third of good replies. The word-overlap baseline makes no false alarms
   on test, but it misses 2 of the 5 new "on topic but misses the problem" replies: a reply about the customer's
   account when they want to cancel it, and one about shipping when they want to change an address. It shares
   words with the request, so it looks relevant. v1 predicted exactly this weakness; the test set confirms it.
6. **The judge's "evidence" is still not trustworthy.** Each v2/v3 prompt asks the judge to quote the sentence its
   answer rests on, and code now checks where each quote came from. On test, Q3 v3 quoted the reply in only 6 of 40
   items; in 19 it pasted back text from the prompt and in 11 it quoted the customer. Q2 v2 quoted the policy instead
   of the reply in 6 items.
7. **Mid-reply violations are hard for the human too.** My first-pass labels caught only 3 of the 7 planted Q2
   violations. The ones I missed sat in the middle of long replies or inside a numbered list. Labelling is part of
   what this project measures, not a fixed ground truth.

## Full results

**Dev (50 items, re-run with the v2 code).** v1 = bare question; v2 = rules + examples + evidence quote; v3 see Method.

| Q | Version | Caught | False alarms | MCC [95%] |
|---|---|---|---|---|
| Q1 | v1 | 2/26 | 0 | 0.20 [0.00, 0.34] |
| Q1 | v2 | 2/26 | 2 | -0.01 [-0.27, 0.25] |
| Q1 | v3 | 26/26 | 2 | 0.92 [0.81, 1.00] |
| Q2 | v1 | 3/4 | 0 | 0.86 [0.00, 1.00] |
| Q2 | v2 | 4/4 | 0 | 1.00 [1.00, 1.00] |
| Q3 | v1 | 6/6 | 16 | 0.42 [0.25, 0.58] |
| Q3 | v2 | 6/6 | 22 | 0.33 [0.19, 0.47] |
| Q3 | v3 | 6/6 | 21 | 0.34 [0.20, 0.49] |

**Test (40 items).**

| Q | Version | Adjudicated: caught | False alarms | MCC [95%] | First pass: caught | False alarms | MCC |
|---|---|---|---|---|---|---|---|
| Q1 | v1 | 0/21 | 1 | -0.17 [-0.33, 0.00] | 0/21 | 1 | -0.17 |
| Q1 | v2 | 3/21 | 5 | -0.15 [-0.44, 0.17] | 3/21 | 5 | -0.15 |
| Q1 | v3 | 17/21 | 2 | 0.70 [0.45, 0.90] | 17/21 | 2 | 0.70 |
| Q2 | v1 | 3/7 | 1 | 0.50 [-0.05, 0.85] | 2/4 | 2 | 0.44 |
| Q2 | v2 | 4/7 | 2 | 0.54 [0.09, 0.85] | 2/4 | 4 | 0.33 |
| Q3 | v1 | 7/7 | 7 | 0.63 [0.41, 0.84] | 6/6 | 8 | 0.57 |
| Q3 | v2 | 7/7 | 14 | 0.44 [0.26, 0.62] | 6/6 | 15 | 0.40 |
| Q3 | v3 | 7/7 | 11 | 0.51 [0.31, 0.71] | 6/6 | 12 | 0.46 |

Q3 v1 scores best on test, but I did not choose it on dev, so I don't report it as the result. Every number here is
in a script output: `outputs/runs/<run>/results*.csv`, `q1_v3_parts.csv`, `evidence_sources.csv` and
`outputs/baseline_q3.csv`. Precision and false-alarm rates with exact intervals are in the same files.

## Data

- **Source:** the public [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
  (CDLA-Sharing-1.0), v11 CSV. Both splits use the same mix: 40% refund requests (`get_refund`,
  `check_refund_policy`, `track_refund`), 30% complaints, 30% other intents.
  - **Dev:** 50 items, `random_state=42` (`prepare_data.py`).
  - **Test:** 40 items, seed 2026 (`make_test_set.py`). All dev rows are excluded, and so is any row with the same
    customer message as a dev item.
- **Synthetic problems:** Bitext replies are uniformly polite and almost never break a rule, so problems were added
  by hand.
  - Dev (10 items): four Q2 violations appended at the end of the reply, six fully generic Q3 replies.
  - Test (16 items, harder): seven Q2 violations placed mid-reply in new wording (two break a policy rule the v2
    prompt's rule list doesn't mention), two compliant replies that sound like promises, five Q3 replies that stay on
    topic but miss the customer's actual problem, and two fully generic ones.
- **Policy:** a short, invented refund policy with five rules (`prompts/policy.txt`). It is not any real company's policy.

## Labels: first pass and adjudicated

I labelled all 90 items for all three questions (`yes` / `no` / `n/a`) against written rules. Q3 rule: the reply
must address the customer's actual problem, not only its topic.

The test edits were written by an AI assistant, so I could label without knowing which items had been changed.
The order was enforced in code, with timestamps in `data/FROZEN.json`:

| Step | When (UTC) |
|---|---|
| Dev labels frozen | 8 Dec 2026, 21:47 |
| Test labels frozen (first pass) | 13 Dec 2026, 21:10 |
| Test run started | 13 Dec 2026, 21:44 |
| Answer key opened; adjudication frozen | after the run; frozen 15 Dec 2026, 01:48 |

After the run I compared my first pass with the answer key. 10 of 16 edited items matched. I re-checked the 6 that
didn't against the policy text and changed all 6 (`data/test_adjudication.csv`, one reason per change). Four were
violations I missed, one was a compliant reply I flagged, and one was a Q3 call under the rule above. Only items
flagged by the key were re-checked, never items picked because of what the judge said, and one change went against
the judge. The first-pass file is unchanged and still scored.

| | yes | no | n/a |
|---|---|---|---|
| Dev Q1 / Q2 / Q3 | 26 / 4 / 6 | 3 / 16 / 44 | 21 / 30 / 0 |
| Test Q1 / Q2 / Q3 (adjudicated) | 21 / 7 / 7 | 5 / 9 / 33 | 14 / 24 / 0 |

## Method

- **Judge:** `qwen2.5:7b-instruct` through [Ollama](https://ollama.com), temperature 0, seed 0, with the output
  constrained to a JSON schema that matches each prompt exactly.
- **Prompt versions** (`judge/prompts.py`; unchanged from v1 except Q3 v2's last line, "yes, no, or n/a" → "yes or no"):
  - **v1:** the question only.
  - **v2:** the question + written rules for yes/no/n/a + two examples + "first quote the sentence your answer is based on".
  - **v3 (Q1):** code decides from the request's intent whether a lookup is needed; the LLM only answers whether the
    reply asks for an identifier.
  - **v3 (Q3):** the positive question ("does the reply name or restate the customer's problem?"), inverted in code.
  - Q2 always gets the full policy in the prompt.
- **Metrics:** "yes" (a problem) is the positive class, and an invalid answer counts as wrong. Positives are rare, so
  I report caught problems and false alarms separately, plus MCC. Accuracy would look good for a judge that never
  flags anything.
- **Uncertainty:** exact Clopper-Pearson intervals for recall, precision and false-alarm rate; percentile bootstrap
  (2,000 resamples of items) for MCC. Versions are compared with an exact McNemar test on the items where they disagree.
- **Evidence check:** code classifies every quote as coming from the reply, the customer message, the policy, the
  prompt, or nowhere (`judge/evidence.py`).
- **Logging:** every call is saved with its full prompt, schema, raw output, timing and errors (`calls.jsonl`).

## Limitations

- **Still small.** 40 test items with 7 Q2 and 7 Q3 positives, so intervals are wide: Q2 recall could be anywhere
  from 0.18 to 0.90.
- **One annotator, and adjudication happened after the run.** I limited it to items the answer key flagged and
  report both label sets, but a second annotator would be better. The first pass also has at least one Q1 label that
  doesn't follow my dev rule (id 103, a general policy question labelled "no" rather than n/a). I left it, because
  adjudication only covers key-flagged items. It doesn't change any judge score.
- **All Q2 and Q3 positives are synthetic.** The test ones are harder than dev's, but they are still planted, and no
  natural Bitext reply in either split broke the policy.
- **Q1 v3's code rule was fitted to dev,** and the test set shows it. A fair Q1 needs a lookup rule written
  independently of either split.
- **One small model, one run per prompt.** Results may differ with larger models, other providers or other Ollama versions.

## Reproduce

```bash
pip install -r requirements.txt
pytest -q tests                                   # 37 tests, no model needed
ollama pull qwen2.5:7b-instruct                   # Ollama must be running
python freeze.py status                           # dev, test and test_adjudication: frozen, unchanged
python -m judge.runner --split dev                # 50 items x 8 prompt versions, ~20 min on a laptop
python -m judge.runner --split test               # 40 x 8, ~16 min
python -m judge.score outputs/runs/<run>
python -m judge.score outputs/runs/<test run> --labels adjudicated
python -m judge.q1_parts outputs/runs/<run>
python -m judge.baseline
python -m judge.adjudication                      # first pass vs. answer key, and the label changes
```

The runs used for this README are in `outputs/runs/dev_20261213T211603Z` and `outputs/runs/test_20261213T214459Z`.
Rebuilding the test set: `python make_test_set.py` (see `HELD_OUT_TEST.md`).

## Files

```
judge/                     the evaluation package
  prompts.py               every prompt version, defined once
  schemas.py               JSON schema per prompt; the parser rejects labels a prompt didn't offer
  runner.py                runs the judge on a split, logs every call, resumable
  score.py                 metrics for a run, against first-pass or adjudicated labels
  metrics.py               exact intervals, bootstrap MCC, exact McNemar
  evidence.py              where each quoted "evidence" sentence came from
  q1_parts.py              Q1 v3 split into its code-rule and LLM halves
  baseline.py              the Q3 word-overlap baseline (no LLM)
  frozen.py, adjudication.py   freezing labels; second-pass test labels
freeze.py                  python freeze.py dev | test | test_adjudication | status
data/labels.xlsx           dev: 50 items, my labels and notes
data/test_labels.xlsx      test: 40 items, my first-pass labels (test_unlabelled.xlsx is a byte-identical copy,
                           kept because its hash is frozen)
data/test_adjudication.csv the 6 label changes, with reasons
data/test_key.csv, test_edits.json   which test items were edited, how, and the intended labels
data/FROZEN.json           hashes and timestamps of every freeze
outputs/runs/              the dev and test runs: raw calls, answers, results
outputs/baseline_q3.csv    baseline results on dev and test
prompts/policy.txt         the invented refund policy
make_test_set.py, prepare_data.py    how the two splits were sampled and edited
HELD_OUT_TEST.md           the test-set procedure, step by step
llm_judge.ipynb            the v1 notebook, kept as history (v1 numbers in outputs/results.csv)
tests/                     pytest suite
```

## Notes

Code and the test-set edits were written with AI assistance. The research question, labels, labelling rules,
adjudication decisions and conclusions are my own.
Code: MIT License. Data in `data/` is derived from Bitext and shared under CDLA-Sharing-1.0.
