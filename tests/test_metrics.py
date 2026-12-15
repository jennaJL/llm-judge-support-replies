"""The new metrics reproduce outputs/results.csv, and the exact intervals are right."""
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from judge.metrics import compare, exact_ci, mcnemar_exact, score


def test_reproduces_published_results(legacy):
    data, _ = legacy
    new = score(data, n_boot=200).set_index(["question", "version"])
    old = pd.read_csv(ROOT / "outputs/results.csv").set_index(["question", "version"])
    for col in ["real_yes", "flagged", "hits", "false_alarms", "missed", "invalid"]:
        assert (new.loc[old.index, col] == old[col]).all(), col
    for col in ["precision", "recall", "mcc", "kappa_binary", "kappa_3_labels"]:
        assert np.allclose(new.loc[old.index, col].round(2), old[col]), col


@pytest.mark.parametrize("k,n,low", [(4, 4, 0.398), (6, 6, 0.541), (26, 26, 0.868)])
def test_exact_lower_bounds_match_readme(k, n, low):
    lo, hi = exact_ci(k, n)
    assert round(lo, 3) == low and hi == 1.0


def test_exact_ci_known_value():
    # 5/10: Clopper-Pearson 95% = [0.187, 0.813]
    lo, hi = exact_ci(5, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.187, 0.813)
    assert exact_ci(0, 6)[0] == 0.0
    assert all(np.isnan(exact_ci(0, 0)))


def test_intervals_contain_point_estimates(legacy):
    data, _ = legacy
    r = score(data, n_boot=200)
    for v, lo, hi in [("recall", "recall_lo", "recall_hi"), ("precision", "precision_lo", "precision_hi")]:
        ok = r[v].isna() | ((r[lo] <= r[v] + 1e-9) & (r[v] <= r[hi] + 1e-9))
        assert ok.all()


def test_mcnemar(legacy):
    data, _ = legacy
    m = mcnemar_exact(data, "q1", "v2", "v3")
    assert m["only_new_right"] > m["only_old_right"] and m["p_exact"] < 0.001
    c = compare(data, "q3", "v2", "v3", n_boot=200)
    assert c["p_exact"] > 0.05          # README: rewording did not fix Q3


def test_baseline_reproduces_notebook(legacy):
    """The ported Q3 baseline gives the notebook's dev result: 6/6 caught, 1 false alarm."""
    from judge.baseline import predict
    data, labels = legacy
    pred = pd.DataFrame({"id": labels["id"], "question": "q3", "version": "baseline", "judge": predict(labels)})
    human = data[["id", "question", "human"]].drop_duplicates()
    r = score(pred.merge(human, on=["id", "question"]), n_boot=50).iloc[0]
    assert (r["hits"], r["false_alarms"], r["missed"]) == (6, 1, 0)


def test_q1_parts_counts_each_half():
    from judge.q1_parts import parts
    d = pd.DataFrame({
        "id": [1, 2, 3, 4], "question": "q1", "version": "v3",
        "called_model": ["True", "True", "False", "True"],
        "human": ["yes", "no", "yes", "n/a"],   # id 3: human wants a lookup, code doesn't; id 4: the reverse
        "judge": ["yes", "yes", "n/a", "no"],   # id 2: LLM wrong
    })
    p = parts(d).set_index("part")
    assert p.loc["code rule (lookup needed?)", ["n", "agree", "disagree_ids"]].tolist() == [4, 2, "3 4"]
    assert p.loc["LLM (asks for an identifier?)", ["n", "agree", "disagree_ids"]].tolist() == [2, 1, "2"]
