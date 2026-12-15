"""The quote check agrees with the hand counts in the README."""
import json
import re

import pandas as pd

from conftest import ROOT
from judge.evidence import source_of
from judge.prompts import POLICY, SPECS


def test_unit_cases():
    reply = "I’m sorry your order is late.  Could you share your order number?"
    cust = "where is my order??"
    assert source_of("Could you share your order number?", reply, cust) == "reply"
    assert source_of("\"I'm sorry your order is late.\"", reply, cust) == "reply"    # quotes, curly apostrophe
    assert source_of("could you share your order number?", reply, cust) == "not_found"  # case-sensitive
    assert source_of("where is my order??", reply, cust) == "customer"
    assert source_of("None", reply, cust) == "none"
    assert source_of("Refunds take 5-10 business days after approval.", reply, cust, POLICY) == "policy"
    assert source_of("Your refund is on its way.", reply, cust) == "not_found"
    assert source_of(None, reply, cust) is None


def _sources(question, version):
    labels = pd.read_excel(ROOT / "data/labels.xlsx")
    f = "outputs/judge_answers_q3_v3.csv" if version == "v3" else "outputs/judge_answers.csv"
    a = pd.read_csv(ROOT / f, keep_default_na=False)
    a = a[(a.question == question) & (a.version == version)].merge(labels, on="id")
    spec = SPECS[(question, version)]
    out = []
    for _, r in a.iterrows():
        ev = json.loads(re.search(r"\{.*\}", r.raw, re.S).group(0)).get("evidence")
        out.append(source_of(ev, r.response, r.instruction, POLICY if question == "q2" else "",
                             spec.build(r.instruction, r.response)))
    return pd.Series(out).value_counts()


def test_readme_q2_v2_policy_quotes():
    assert _sources("q2", "v2")["policy"] == 7        # README finding 4


def test_readme_q3_v3_reply_quotes():
    assert _sources("q3", "v3")["reply"] == 17        # README finding 4: 17 of 50
