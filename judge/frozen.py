"""Freeze label files and refuse to run the judge on a split whose labels are not frozen.

data/FROZEN.json records the SHA-256 of each split's files at the moment you freeze them.
judge.runner calls check() before any model call: if a frozen file has changed, or the test
labels were never frozen, it stops. That makes "labels before any judge run" a rule the code
enforces rather than a promise.
"""
import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "FROZEN.json"

SPLITS = {
    "dev": {"labels": "data/labels.xlsx",
            "also": ["prompts/policy.txt"]},
    "test": {"labels": "data/test_labels.xlsx",
             "also": ["data/test_unlabelled.xlsx", "data/test_key.csv", "data/test_edits.json",
                      "prompts/policy.txt", "judge/prompts.py"]},
    # second-pass test labels, frozen separately after the first pass was compared with the key
    "test_adjudication": {"labels": "data/test_adjudication.csv",
                          "also": ["data/test_labels.xlsx"]},
}
VALID = {"yes", "no", "n/a"}


def sha256(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def load_manifest():
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def validate_test_labels():
    """Every test item labelled with yes/no/n/a, and the item text untouched."""
    lab = pd.read_excel(ROOT / SPLITS["test"]["labels"], keep_default_na=False) 
    blank = pd.read_excel(ROOT / "data/test_unlabelled.xlsx", keep_default_na=False)
    problems = []
    if sorted(lab["id"]) != sorted(blank["id"]):
        problems.append("ids differ from data/test_unlabelled.xlsx")
    m = blank.merge(lab, on="id", suffixes=("_orig", ""))
    for col in ["instruction", "response"]:
        changed = m.loc[m[col + "_orig"].astype(str).str.strip() != m[col].astype(str).str.strip(), "id"].tolist()
        if changed:
            problems.append(f"{col} text changed for ids {changed}")
    for q in ["q1_human", "q2_human", "q3_human"]:
        vals = lab[q].astype(str).str.strip().str.lower()
        bad = lab.loc[~vals.isin(VALID), "id"].tolist()
        if bad:
            problems.append(f"{q}: missing or invalid label for ids {bad} (write yes, no or n/a explicitly)")
    return problems


def freeze(split, force=False):
    manifest = load_manifest()
    if split in manifest and not force:
        raise SystemExit(f"{split} is already frozen ({manifest[split]['frozen_at']}). "
                         "Re-freezing after a judge run would defeat the point; use --force only for a documented fix.")
    if split == "test_adjudication":
        check("test")  # the first pass must be frozen and unchanged
        from .adjudication import apply
        apply(pd.read_excel(ROOT / SPLITS["test"]["labels"], keep_default_na=False))  # raises if inconsistent
    if split == "test":
        problems = validate_test_labels()
        if problems:
            raise SystemExit("Not freezing. Fix first:\n  " + "\n  ".join(problems))
    files = [SPLITS[split]["labels"]] + SPLITS[split]["also"]
    entry = {"frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
             "files": {f: sha256(f) for f in files}}
    history = manifest.get("_history", [])
    history.append({"split": split, **entry, "forced": bool(force and split in manifest)})
    manifest[split], manifest["_history"] = entry, history
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    return entry


def check(split):
    """Raise if this split is not frozen or any frozen file changed since."""
    entry = load_manifest().get(split)
    if entry is None:
        raise RuntimeError(f"{split} labels are not frozen. Label them, then run: python freeze.py {split}")
    changed = [f for f, h in entry["files"].items() if not (ROOT / f).exists() or sha256(f) != h]
    if changed:
        raise RuntimeError(f"{split}: these files changed after freezing: {changed}")
    return entry
