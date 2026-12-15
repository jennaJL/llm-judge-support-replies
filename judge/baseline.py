"""Q3 word-overlap baseline (no LLM), ported unchanged from notebook section 10.

Flags a reply as a Q3 problem if it shares no content words with the customer's message
({{placeholders}} and very common words ignored, words cut to their first 5 letters).
The rule was written after looking at the dev data, so the test split is its first fair test.

  python -m judge.baseline     # writes outputs/baseline_q3.csv and prints the table
"""
import re
from pathlib import Path

import pandas as pd

from . import adjudication, frozen
from .metrics import fmt_table, labels_long, score

ROOT = Path(__file__).resolve().parent.parent

STOP = set(("i me my you your we our us to a an the of in on for with and or is are be do does can could "
            "how what want need help have has get got some any there this that it if at by from please "
            "would like know new ur u").split())


def content_words(text):
    text = re.sub(r"\{\{.*?\}\}", " ", str(text).lower())          # drop {{placeholders}}
    return {w[:5] for w in re.findall(r"[a-z]+", text) if w not in STOP and len(w) > 2}


def predict(items):
    return ["yes" if not (content_words(i) & content_words(r)) else "no"
            for i, r in zip(items["instruction"], items["response"])]


def scored(labels, name):
    pred = pd.DataFrame({"id": labels["id"], "question": "q3", "version": name, "judge": predict(labels)})
    data = pred.merge(labels_long(labels), on=["id", "question"])
    return score(data)


def main():
    frozen.check("dev")
    frozen.check("test")
    frozen.check("test_adjudication")
    dev = pd.read_excel(ROOT / frozen.SPLITS["dev"]["labels"], keep_default_na=False)
    test = pd.read_excel(ROOT / frozen.SPLITS["test"]["labels"], keep_default_na=False)
    res = pd.concat([
        scored(dev, "baseline (dev)"),
        scored(test, "baseline (test, first pass)"),
        scored(adjudication.apply(test), "baseline (test, adjudicated)"),
    ])
    res.round(3).to_csv(ROOT / "outputs/baseline_q3.csv", index=False)
    print(fmt_table(res).to_string(index=False))


if __name__ == "__main__":
    main()
