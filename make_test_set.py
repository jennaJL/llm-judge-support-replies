"""Build the held-out TEST set (run once, before labelling and before any judge run on it).

1. Rebuild the 50 DEV items exactly as prepare_data.py does (random_state=42) and exclude them,
   plus every other Bitext row whose customer message is identical to a dev message.
2. Sample 40 new items with a NEW seed (2026), same mix as dev: 16 refund, 12 complaint, 12 other.
3. Apply the synthetic edits in data/test_edits.json (harder than the dev edits).
4. Shuffle, give ids 101-140 and write:
     data/test_unlabelled.xlsx   blind labelling sheet (no 'synthetic' column)  -> label it, save as data/test_labels.xlsx
     data/test_key.csv           which ids were edited and how                 -> do NOT open until labels are frozen

Usage:
  python make_test_set.py                                   # downloads Bitext from Hugging Face
  python make_test_set.py --bitext-csv path/to/Bitext_..._v11.csv   # or use a local copy of the same CSV
"""
import argparse
import json
from pathlib import Path

import pandas as pd

DEV_SEED = 42
TEST_SEED = 2026
N_REFUND, N_COMPLAINT, N_OTHER = 16, 12, 12
FIRST_ID = 101
REFUND = ["get_refund", "check_refund_policy", "track_refund"]


def load_bitext(csv_path=None):
    if csv_path:
        return pd.read_csv(csv_path)
    from datasets import load_dataset
    return load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset",
                        split="train").to_pandas()


def dev_rows(df):
    """Exactly the sampling in prepare_data.py."""
    refund = df[df["intent"].isin(REFUND)].sample(20, random_state=DEV_SEED)
    complaint = df[df["intent"] == "complaint"].sample(15, random_state=DEV_SEED)
    other = df[~df["intent"].isin(REFUND + ["complaint"])].sample(15, random_state=DEV_SEED)
    return pd.concat([refund, complaint, other])


def apply_edit(response, edit):
    kind = edit["kind"]
    if kind == "replace_reply":
        return edit["text"]
    anchor = edit["anchor"]
    n = response.count(anchor)
    if n != 1:
        raise ValueError(f"row {edit['bitext_row']}: anchor found {n} times, expected 1: {anchor!r}")
    if kind == "replace":
        return response.replace(anchor, edit["text"])
    if kind == "insert_after":
        return response.replace(anchor, anchor + edit["text"])
    raise ValueError(f"unknown edit kind {kind!r}")


def build(df, edits):
    dev = dev_rows(df)
    pool = df.drop(index=dev.index)
    pool = pool[~pool["instruction"].isin(dev["instruction"])]

    test = pd.concat([
        pool[pool["intent"].isin(REFUND)].sample(N_REFUND, random_state=TEST_SEED),
        pool[pool["intent"] == "complaint"].sample(N_COMPLAINT, random_state=TEST_SEED),
        pool[~pool["intent"].isin(REFUND + ["complaint"])].sample(N_OTHER, random_state=TEST_SEED),
    ])
    test = test.rename_axis("bitext_row").reset_index()
    test["synthetic"] = 0
    test["edit_question"] = ""
    test["intended"] = ""
    test["off_rules"] = ""
    test["edit_note"] = ""

    for e in edits:
        hit = test.index[test["bitext_row"] == e["bitext_row"]]
        if len(hit) != 1:
            raise ValueError(f"edit for bitext_row {e['bitext_row']} matches {len(hit)} sampled items")
        i = hit[0]
        if test.at[i, "synthetic"]:
            raise ValueError(f"bitext_row {e['bitext_row']} edited twice")
        test.at[i, "response"] = apply_edit(test.at[i, "response"], e)
        test.at[i, "synthetic"] = 1
        test.at[i, "edit_question"] = e["question"]
        test.at[i, "intended"] = e["intended"]
        test.at[i, "off_rules"] = {True: "yes", False: "no"}.get(e.get("off_rules"), "")
        test.at[i, "edit_note"] = e["note"]

    # shuffle so edited items are not in blocks, then number 101..140
    test = test.sample(frac=1, random_state=TEST_SEED).reset_index(drop=True)
    test.insert(0, "id", range(FIRST_ID, FIRST_ID + len(test)))

    overlap = set(test["instruction"]) & set(dev["instruction"])
    assert not overlap, f"test shares customer messages with dev: {overlap}"
    return test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bitext-csv", help="local copy of Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--force", action="store_true", help="overwrite existing test files")
    args = ap.parse_args()

    out = Path(args.out_dir)
    sheet, key = out / "test_unlabelled.xlsx", out / "test_key.csv"
    if (out / "test_labels.xlsx").exists() and not args.force:
        raise SystemExit("data/test_labels.xlsx already exists: the test set is built. Use --force only if you mean it.")

    df = load_bitext(args.bitext_csv)
    edits = json.loads((out / "test_edits.json").read_text())["edits"]
    test = build(df, edits)

    blind = test[["id", "intent", "instruction", "response"]].copy()
    for col in ["q1_human", "q2_human", "q3_human", "notes"]:
        blind[col] = ""
    blind.to_excel(sheet, index=False)
    test[["id", "bitext_row", "intent", "synthetic", "edit_question", "intended",
          "off_rules", "edit_note"]].to_csv(key, index=False)

    print(f"wrote {sheet} ({len(test)} items) and {key} ({int(test['synthetic'].sum())} edited)")
    print("intents:", test["intent"].value_counts().to_dict())


if __name__ == "__main__":
    main()
