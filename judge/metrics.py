"""Scores with exact intervals.

Positive class = "yes" (a problem). An invalid judge answer always counts as wrong.

Proportions (recall, precision, false-alarm rate) get exact Clopper-Pearson 95% intervals:
they are binomial counts, so no resampling is needed, and they stay valid at 4/4 or 0/6,
where a bootstrap interval collapses to [1.00, 1.00].
MCC and kappa have no exact interval, so they keep a percentile bootstrap. The bootstrap now
reports how many resamples were dropped for having no positives (it used to drop them silently).
Version comparisons add an exact McNemar test on the items where the two versions disagree.
"""
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest
from sklearn.metrics import cohen_kappa_score, confusion_matrix, matthews_corrcoef

LABELS = ["yes", "no", "n/a"]


def binarize(g):
    """human/judge label columns -> 0/1 arrays; an invalid answer is set to the wrong value."""
    h = (g["human"] == "yes").astype(int).to_numpy()
    j = (g["judge"] == "yes").astype(int).to_numpy().copy()
    bad = (g["judge"] == "invalid").to_numpy()
    j[bad] = 1 - h[bad]
    return h, j


def exact_ci(k, n, conf=0.95):
    """Clopper-Pearson interval for k successes out of n. (nan, nan) if n == 0."""
    if n == 0:
        return (np.nan, np.nan)
    a = 1 - conf
    low = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    high = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return (float(low), float(high))


def bootstrap_ci(h, j, metric, n_boot=2000, seed=42):
    """Percentile bootstrap over items. Returns (low, high, n_used)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(h), len(h))
        if h[idx].sum() == 0:
            continue
        vals.append(metric(h[idx], j[idx]))
    if not vals:
        return (np.nan, np.nan, 0)
    low, high = np.percentile(vals, [2.5, 97.5])
    return (float(low), float(high), len(vals))


def score_group(g, n_boot=2000, seed=42):
    h, j = binarize(g)
    tn, fp, fn, tp = confusion_matrix(h, j, labels=[0, 1]).ravel()
    rec_lo, rec_hi = exact_ci(tp, tp + fn)
    pre_lo, pre_hi = exact_ci(tp, tp + fp)
    fa_lo, fa_hi = exact_ci(fp, fp + tn)
    mcc_lo, mcc_hi, used = bootstrap_ci(h, j, matthews_corrcoef, n_boot, seed)
    return {
        "n": len(h), "real_yes": int(h.sum()), "flagged": int(j.sum()),
        "hits": int(tp), "false_alarms": int(fp), "missed": int(fn),
        "invalid": int((g["judge"] == "invalid").sum()),
        "recall": tp / (tp + fn) if tp + fn else np.nan, "recall_lo": rec_lo, "recall_hi": rec_hi,
        "precision": tp / (tp + fp) if tp + fp else np.nan, "precision_lo": pre_lo, "precision_hi": pre_hi,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else np.nan, "far_lo": fa_lo, "far_hi": fa_hi,
        "mcc": matthews_corrcoef(h, j), "mcc_lo": mcc_lo, "mcc_hi": mcc_hi, "mcc_boot_used": used,
        "kappa_binary": cohen_kappa_score(h, j),
        "kappa_3_labels": cohen_kappa_score(g["human"], g["judge"]),
    }


def score(data, n_boot=2000, seed=42):
    """data: one row per (id, question, version) with columns human, judge."""
    rows = [{"question": q, "version": v, **score_group(g, n_boot, seed)}
            for (q, v), g in data.groupby(["question", "version"])]
    return pd.DataFrame(rows)


def _pair(data, q, old, new):
    a = data[(data.question == q) & (data.version == old)].sort_values("id")
    b = data[(data.question == q) & (data.version == new)].sort_values("id")
    if a["id"].tolist() != b["id"].tolist():
        raise ValueError(f"{q}: {old} and {new} were not run on the same items")
    h, j_old = binarize(a)
    _, j_new = binarize(b)
    return h, j_old, j_new


def mcnemar_exact(data, q, old, new):
    """Exact McNemar test: among items where exactly one version is right, is it 50/50?"""
    h, j_old, j_new = _pair(data, q, old, new)
    old_ok, new_ok = j_old == h, j_new == h
    only_old = int((old_ok & ~new_ok).sum())
    only_new = int((new_ok & ~old_ok).sum())
    n = only_old + only_new
    p = binomtest(only_new, n, 0.5).pvalue if n else 1.0
    return {"only_old_right": only_old, "only_new_right": only_new, "p_exact": float(p)}


def paired_bootstrap(data, q, old, new, metric=matthews_corrcoef, n_boot=2000, seed=42):
    h, j_old, j_new = _pair(data, q, old, new)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(h), len(h))
        if h[idx].sum() == 0:
            continue
        diffs.append(metric(h[idx], j_new[idx]) - metric(h[idx], j_old[idx]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean_diff": float(diffs.mean()), "lo": float(lo), "hi": float(hi),
            "share_new_better": float((diffs > 0).mean()), "n_used": len(diffs)}


def compare(data, q, old, new, **kw):
    return {"question": q, "old": old, "new": new,
            **mcnemar_exact(data, q, old, new), **paired_bootstrap(data, q, old, new, **kw)}


def labels_long(labels):
    """Wide label sheet (q1_human ...) -> long table (id, question, human). Blank = n/a, as in dev."""
    lab = labels.copy()
    for q in ["q1_human", "q2_human", "q3_human"]:
        lab[q] = lab[q].fillna("n/a").astype(str).str.strip().str.lower().replace({"": "n/a", "nan": "n/a"})
    long = lab.melt(id_vars=["id"], value_vars=["q1_human", "q2_human", "q3_human"],
                    var_name="question", value_name="human")
    long["question"] = long["question"].str.replace("_human", "")
    return long


def fmt_table(res):
    """Compact human-readable table: value [low, high]."""
    def iv(v, lo, hi):
        return "-" if pd.isna(v) else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"
    out = res[["question", "version", "n", "real_yes", "hits", "false_alarms", "missed", "invalid"]].copy()
    out["recall [exact 95%]"] = [iv(*r) for r in res[["recall", "recall_lo", "recall_hi"]].to_numpy()]
    out["precision [exact 95%]"] = [iv(*r) for r in res[["precision", "precision_lo", "precision_hi"]].to_numpy()]
    out["false-alarm rate [exact 95%]"] = [iv(*r) for r in res[["false_alarm_rate", "far_lo", "far_hi"]].to_numpy()]
    out["MCC [bootstrap 95%]"] = [iv(*r) for r in res[["mcc", "mcc_lo", "mcc_hi"]].to_numpy()]
    return out
