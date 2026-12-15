"""Second-pass (adjudicated) test labels, kept separate from the frozen first pass.

After the test run, the first-pass labels were compared with the answer key (data/test_key.csv).
Every edited item where they disagreed was re-checked against the policy text and the written
rules, and each decision is recorded in data/test_adjudication.csv with a reason.

Rules that keep this honest:
- The first-pass file (data/test_labels.xlsx) is never edited. It stays frozen and is still scored.
- Only items flagged by the key are re-checked, never items picked because of what the judge said.
- The adjudication file is frozen too (python freeze.py test_adjudication), so it can't drift.

  python -m judge.adjudication        # first pass vs. key, and the label changes
"""
from pathlib import Path

import pandas as pd

from . import frozen

ROOT = Path(__file__).resolve().parent.parent
ADJ_FILE = "data/test_adjudication.csv"
KEY_FILE = "data/test_key.csv"


def load_adjudication():
    adj = pd.read_csv(ROOT / ADJ_FILE, keep_default_na=False)
    for col in ["question", "first_pass", "adjudicated"]:
        adj[col] = adj[col].astype(str).str.strip().str.lower()
    return adj


def apply(labels):
    """Return a copy of the wide first-pass label sheet with the adjudicated labels filled in.

    Refuses if an entry's first_pass value doesn't match the frozen first-pass label,
    so the file can't silently describe a different starting point.
    """
    adj = load_adjudication()
    out = labels.copy()
    for _, r in adj.iterrows():
        col = r["question"] + "_human"
        rows = out["id"] == r["id"]
        if rows.sum() != 1:
            raise ValueError(f"adjudication: id {r['id']} not found exactly once")
        current = str(out.loc[rows, col].iloc[0]).strip().lower()
        if current != r["first_pass"]:
            raise ValueError(f"adjudication: id {r['id']} {r['question']} first pass is "
                             f"{current!r}, file says {r['first_pass']!r}")
        out.loc[rows, col] = r["adjudicated"]
    return out


def key_agreement(labels):
    """For each edited test item: the intended label vs. the first-pass label."""
    key = pd.read_csv(ROOT / KEY_FILE, keep_default_na=False)
    edited = key[key["synthetic"].astype(str) == "1"].merge(labels, on="id", suffixes=("", "_lab"))
    edited["first_pass"] = [str(r[r["edit_question"] + "_human"]).strip().lower()
                            for _, r in edited.iterrows()]
    edited["agrees"] = edited["first_pass"] == edited["intended"]
    return edited[["id", "edit_question", "intended", "first_pass", "agrees", "off_rules", "edit_note"]]


def main():
    frozen.check("test")
    labels = pd.read_excel(ROOT / frozen.SPLITS["test"]["labels"], keep_default_na=False)
    ka = key_agreement(labels)
    print(f"First pass vs. key on edited items: {ka['agrees'].sum()}/{len(ka)} agree")
    for q, g in ka.groupby("edit_question"):
        print(f"  {q}: {g['agrees'].sum()}/{len(g)}")
    q2_yes = ka[(ka["edit_question"] == "q2") & (ka["intended"] == "yes")]
    print(f"  q2 planted violations caught in first pass: {q2_yes['agrees'].sum()}/{len(q2_yes)}")
    print("\nLabel changes in", ADJ_FILE)
    print(load_adjudication()[["id", "question", "first_pass", "adjudicated"]].to_string(index=False))


if __name__ == "__main__":
    main()
