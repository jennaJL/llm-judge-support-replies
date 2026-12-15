"""Score a run directory against the frozen labels for its split.

  python -m judge.score outputs/runs/test_20261208T101500Z
  python -m judge.score outputs/runs/test_20261208T101500Z --labels adjudicated

--labels first_pass (default) scores against the frozen labels. --labels adjudicated (test only)
applies data/test_adjudication.csv on top of them and writes the same files with an
"_adjudicated" suffix, so both versions sit side by side.

Writes results.csv (all numbers), results_table.md (readable), evidence_sources.csv and
comparisons.csv (exact McNemar + paired bootstrap for each question's consecutive versions)
into the run directory.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import adjudication, frozen
from .metrics import compare, fmt_table, labels_long, score

ROOT = Path(__file__).resolve().parent.parent


def load_run(run_dir, which="first_pass"):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    split = meta["split"]
    frozen.check(split)
    labels = pd.read_excel(ROOT / frozen.SPLITS[split]["labels"], keep_default_na=False)
    if which == "adjudicated":
        if split != "test":
            raise ValueError("adjudicated labels exist only for the test split")
        frozen.check("test_adjudication")
        labels = adjudication.apply(labels)
    answers = pd.read_csv(run_dir / "answers.csv", keep_default_na=False)
    data = answers.merge(labels_long(labels), on=["id", "question"], how="left")
    missing = data["human"].isna().sum()
    if missing:
        raise ValueError(f"{missing} answers have no human label")
    return run_dir, meta, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--labels", choices=["first_pass", "adjudicated"], default="first_pass")
    args = ap.parse_args()
    run_dir, meta, data = load_run(args.run_dir, args.labels)
    sfx = "" if args.labels == "first_pass" else "_adjudicated"
    print(f"Labels: {args.labels}\n")

    res = score(data)
    res.round(3).to_csv(run_dir / f"results{sfx}.csv", index=False)
    table = fmt_table(res)
    md = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    md += ["| " + " | ".join(str(x) for x in row) + " |" for row in table.to_numpy()]
    (run_dir / f"results_table{sfx}.md").write_text("\n".join(md) + "\n")
    print(table.to_string(index=False))

    called = data[data["called_model"].astype(str) == "True"]
    if len(called):
        src = pd.crosstab([called["question"], called["version"]], called["evidence_source"].replace("", "(no field)"))
        src.to_csv(run_dir / "evidence_sources.csv")
        print("\nWhere the quoted evidence came from:\n", src.to_string())

    comps = []
    for q in sorted(data["question"].unique()):
        versions = sorted(data.loc[data["question"] == q, "version"].unique())
        for old, new in zip(versions, versions[1:]):
            comps.append(compare(data, q, old, new))
    if comps:
        c = pd.DataFrame(comps).round(3)
        c.to_csv(run_dir / f"comparisons{sfx}.csv", index=False)
        print("\nVersion comparisons:\n", c.to_string(index=False))


if __name__ == "__main__":
    main()
