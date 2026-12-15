import sys
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def legacy_data():
    """Rebuild the notebook's scored table from the saved answers (no model calls)."""
    from judge.metrics import labels_long
    labels = pd.read_excel(ROOT / "data/labels.xlsx")
    a = pd.read_csv(ROOT / "outputs/judge_answers.csv", keep_default_na=False)
    v3 = pd.read_csv(ROOT / "outputs/judge_answers_q1_v3.csv", keep_default_na=False)
    q3 = pd.read_csv(ROOT / "outputs/judge_answers_q3_v3.csv", keep_default_na=False)
    cols = ["id", "question", "version", "raw", "judge"]
    allans = pd.concat([a[cols], v3[cols], q3[cols]])
    return allans.merge(labels_long(labels), on=["id", "question"]), labels


@pytest.fixture(scope="session")
def legacy():
    return legacy_data()


class FakeOllama:
    """Stands in for the ollama module: records prompts, returns a fixed JSON answer."""

    def __init__(self, answer="no", evidence="none"):
        self.calls = []
        self.answer, self.evidence = answer, evidence

    def chat(self, model, messages, format=None, options=None):
        self.calls.append({"prompt": messages[0]["content"], "format": format, "options": options})
        body = {"answer": self.answer}
        if format and "evidence" in format.get("properties", {}):
            body = {"evidence": self.evidence, **body}
        if format and self.answer not in format["properties"]["answer"]["enum"]:
            body["answer"] = format["properties"]["answer"]["enum"][0]
        import json
        return {"message": {"content": json.dumps(body)}}

    def show(self, model):
        return {"modified_at": "test", "details": {"family": "fake"}}


@pytest.fixture
def fake_ollama():
    return FakeOllama()
