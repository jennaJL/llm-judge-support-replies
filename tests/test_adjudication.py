"""Adjudicated labels are applied on top of the frozen first pass, never instead of it."""
import shutil

import pandas as pd
import pytest

import judge.adjudication as adjudication
import judge.frozen as frozen
from conftest import ROOT


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for d in ["data", "prompts", "judge"]:
        shutil.copytree(ROOT / d, tmp_path / d)
    monkeypatch.setattr(frozen, "ROOT", tmp_path)
    monkeypatch.setattr(frozen, "MANIFEST", tmp_path / "data" / "FROZEN.json")
    monkeypatch.setattr(adjudication, "ROOT", tmp_path)
    return tmp_path


def first_pass(repo):
    return pd.read_excel(repo / "data/test_labels.xlsx", keep_default_na=False)


def test_apply_changes_only_listed_labels(repo):
    before = first_pass(repo)
    after = adjudication.apply(before)
    adj = adjudication.load_adjudication()
    changed = set()
    for q in ["q1_human", "q2_human", "q3_human"]:
        diff = before.loc[before[q] != after[q], "id"].tolist()
        changed |= {(i, q.replace("_human", "")) for i in diff}
    assert changed == set(zip(adj["id"], adj["question"]))
    assert before.equals(first_pass(repo))  # the input sheet itself is untouched


def test_apply_refuses_wrong_first_pass(repo):
    adj = adjudication.load_adjudication()
    adj.loc[0, "first_pass"] = adj.loc[0, "adjudicated"]
    adj.to_csv(repo / "data/test_adjudication.csv", index=False)
    with pytest.raises(ValueError, match="first pass is"):
        adjudication.apply(first_pass(repo))


def test_freezing_adjudication_needs_frozen_test(repo):
    (repo / "data" / "FROZEN.json").unlink(missing_ok=True)
    with pytest.raises(RuntimeError, match="not frozen"):
        frozen.freeze("test_adjudication")
