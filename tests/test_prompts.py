"""Prompts match the published notebook, and every schema matches its prompt."""
import json
import os
import re
import sys
import types

import pandas as pd
import pytest

from conftest import ROOT
from judge.prompts import SPECS, labels_phrase
from judge.schemas import parse, schema_for


def notebook_namespace():
    """Execute the notebook's prompt cells with a fake ollama that records prompts."""
    nb = json.loads((ROOT / "llm_judge.ipynb").read_text())
    src = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    sent = []

    class _Fake:
        def chat(self, model, messages, format=None, options=None):
            sent.append(messages[0]["content"])
            return {"message": {"content": '{"evidence": "none", "answer": "no"}'}}

    fake = types.ModuleType("ollama")
    fake.chat = _Fake().chat
    sys.modules["ollama"] = fake
    ns = {"pd": pd, "json": json, "re": re, "ollama": fake, "MODEL": "m", "RUN_JUDGE": False,
          "parse": lambda raw: "no"}
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        for i in (6, 12, 14):
            exec(src[i], ns)
    finally:
        os.chdir(cwd)
    return ns, sent


@pytest.fixture(scope="module")
def nb():
    return notebook_namespace()


ITEM = ("I want my money back for order 123", "Sure, could you share your order number?")


@pytest.mark.parametrize("q", ["q1", "q2", "q3"])
@pytest.mark.parametrize("v", ["v1", "v2"])
def test_v1_v2_prompts_match_notebook(nb, q, v):
    ns, _ = nb
    old = ns["build_prompt"](q, v, *ITEM)
    new = SPECS[(q, v)].build(*ITEM)
    if (q, v) == ("q3", "v2"):     # the one intended change: rules define yes/no only
        assert new == old.replace("Then answer yes, no, or n/a.", "Then answer yes or no.")
    else:
        assert new == old


def test_v3_prompts_match_notebook(nb):
    ns, sent = nb
    sent.clear()
    ns["ask_yn"](ns["ASKS_Q"], *ITEM)
    ns["ask_yn_raw"](ns["ACK_Q"], *ITEM)
    assert sent[0] == SPECS[("q1", "v3")].build(*ITEM)
    assert sent[1] == SPECS[("q3", "v3")].build(*ITEM)


@pytest.mark.parametrize("key", list(SPECS))
def test_schema_matches_prompt(key):
    spec = SPECS[key]
    prompt = spec.build(*ITEM)
    schema = schema_for(spec)
    closing = prompt.rsplit("\n", 1)[-1]
    # the labels the prompt asks for are exactly the labels the schema allows
    assert labels_phrase(tuple(schema["properties"]["answer"]["enum"])) + "." in closing
    assert ("n/a" in closing) == ("n/a" in schema["properties"]["answer"]["enum"])
    # evidence is required by the schema if and only if the prompt asks for a quote
    asks_quote = "copy the exact sentence" in closing
    assert asks_quote == ("evidence" in schema["required"])
    assert list(schema["properties"])[-1] == "answer"   # quote first, then answer


def test_parse_rejects_labels_outside_schema():
    spec = SPECS[("q3", "v2")]
    assert parse('{"evidence": "x", "answer": "n/a"}', spec)[0] == "invalid"
    assert parse('{"evidence": "x", "answer": "Yes"}', spec) == ("yes", "x")
    assert parse("not json", spec)[0] == "invalid"
    assert parse('{"answer": "no"}', spec)[0] == "invalid"        # evidence missing
    assert parse('{"answer": "n/a"}', SPECS[("q1", "v1")]) == ("n/a", None)


def test_inversion_and_code_rule():
    s = SPECS[("q1", "v3")]
    assert s.code_rule({"intent": "check_refund_policy"}) == "n/a"
    assert s.code_rule({"intent": "complaint"}) is None
    assert s.final("no") == "yes" and s.final("yes") == "no" and s.final("invalid") == "invalid"
    assert SPECS[("q3", "v3")].final("yes") == "no"
