"""Q1 v3 split into its two halves: the code rule and the LLM.

Q1 v3 = code decides from the request's intent whether a lookup is needed; the LLM only answers
"does the reply ask for an identifier?". This reports each half against the human labels:

- code part: does the code's "lookup needed" (intent in LOOKUP_INTENTS) match the human's
  "lookup needed" (label yes or no, rather than n/a)?
- LLM part: on items the code sent to the model AND the human labelled yes or no,
  does the model's answer match the human label?

  python -m judge.q1_parts outputs/runs/<run>     # writes q1_v3_parts.csv into the run folder
"""
import argparse

import pandas as pd

from .score import load_run


def parts(data):
    d = data[(data["question"] == "q1") & (data["version"] == "v3")].copy()
    d["code_lookup"] = d["called_model"].astype(str) == "True"
    d["human_lookup"] = d["human"].isin(["yes", "no"])
    llm = d[d["code_lookup"] & d["human_lookup"]]
    code_wrong = d[d["code_lookup"] != d["human_lookup"]]
    llm_wrong = llm[llm["judge"] != llm["human"]]
    return pd.DataFrame([
        {"part": "code rule (lookup needed?)", "n": len(d), "agree": len(d) - len(code_wrong),
         "disagree_ids": " ".join(map(str, code_wrong["id"]))},
        {"part": "LLM (asks for an identifier?)", "n": len(llm), "agree": len(llm) - len(llm_wrong),
         "disagree_ids": " ".join(map(str, llm_wrong["id"]))},
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run_dir, _, data = load_run(args.run_dir)
    p = parts(data)
    p.to_csv(run_dir / "q1_v3_parts.csv", index=False)
    print(p.to_string(index=False))


if __name__ == "__main__":
    main()
