"""The runner refuses unfrozen labels, logs every call, and applies code rules."""
import json
import shutil

import pandas as pd
import pytest

import judge.frozen as frozen
import judge.runner as runner
from conftest import ROOT, FakeOllama


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A throwaway copy of the repo so freezing does not touch the real data/FROZEN.json."""
    for d in ["data", "prompts", "judge"]:
        shutil.copytree(ROOT / d, tmp_path / d)
    (tmp_path / "data" / "FROZEN.json").unlink(missing_ok=True)
    monkeypatch.setattr(frozen, "ROOT", tmp_path)
    monkeypatch.setattr(frozen, "MANIFEST", tmp_path / "data" / "FROZEN.json")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    return tmp_path


def test_refuses_unfrozen_split(repo):
    with pytest.raises(RuntimeError, match="not frozen"):
        runner.run("test", client=FakeOllama(), log=lambda *_: None)
    with pytest.raises(RuntimeError, match="not frozen"):
        runner.run("dev", client=FakeOllama(), log=lambda *_: None)


def test_test_freeze_requires_complete_labels(repo):
    blank = pd.read_excel(repo / "data/test_unlabelled.xlsx")
    blank.to_excel(repo / "data/test_labels.xlsx", index=False)
    with pytest.raises(SystemExit, match="missing or invalid label"):
        frozen.freeze("test")
    blank[["q1_human", "q2_human", "q3_human"]] = "no"
    blank.loc[0, "response"] = "edited by accident"
    blank.to_excel(repo / "data/test_labels.xlsx", index=False)
    with pytest.raises(SystemExit, match="response text changed"):
        frozen.freeze("test")


def test_dev_run_logs_everything(repo):
    frozen.freeze("dev")
    client = FakeOllama(answer="no", evidence="none")
    out = runner.run("dev", client=client, out_dir=repo / "run", log=lambda *_: None)
    recs = [json.loads(l) for l in (out / "calls.jsonl").read_text().splitlines()]
    assert len(recs) == 50 * 8
    rule = [r for r in recs if not r["called_model"]]
    assert rule and all(r["question"] == "q1" and r["version"] == "v3" and r["judge"] == "n/a" for r in rule)
    assert len(client.calls) == 50 * 8 - len(rule)
    called = [r for r in recs if r["called_model"]]
    assert all(r["raw"] and r["prompt"] and r["schema"] for r in called)
    # schemas really follow the prompt: v1 has no evidence field, q3 v2 has no n/a
    v1 = next(r for r in called if r["version"] == "v1")
    assert "evidence" not in v1["schema"]["properties"]
    q3v2 = next(r for r in called if (r["question"], r["version"]) == ("q3", "v2"))
    assert q3v2["schema"]["properties"]["answer"]["enum"] == ["yes", "no"]
    # inversion: model said "no" (no identifier asked) -> problem
    q1v3 = next(r for r in called if (r["question"], r["version"]) == ("q1", "v3"))
    assert q1v3["answer"] == "no" and q1v3["judge"] == "yes"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["n_calls"] == len(client.calls) and meta["frozen"]["files"]


def test_refuses_after_labels_change(repo):
    frozen.freeze("dev")
    lab = pd.read_excel(repo / "data/labels.xlsx")
    lab.loc[0, "q3_human"] = "yes"
    lab.to_excel(repo / "data/labels.xlsx", index=False)
    with pytest.raises(RuntimeError, match="changed after freezing"):
        runner.run("dev", client=FakeOllama(), log=lambda *_: None)


def test_resume_skips_done_calls(repo):
    frozen.freeze("dev")
    out = runner.run("dev", keys=[("q2", "v2")], client=FakeOllama(), out_dir=repo / "r", log=lambda *_: None)
    lines = (out / "calls.jsonl").read_text().splitlines()
    (out / "calls.jsonl").write_text("\n".join(lines[:20]) + "\n")
    client = FakeOllama()
    runner.run("dev", keys=[("q2", "v2")], client=client, resume=out, log=lambda *_: None)
    assert len(client.calls) == 30
    assert len((out / "calls.jsonl").read_text().splitlines()) == 50
