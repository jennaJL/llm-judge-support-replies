"""Every prompt version, defined once.

Each PromptSpec says which labels the model may answer and whether it must quote evidence.
The prompt's closing instruction AND the JSON schema (judge/schemas.py) are both generated
from those two fields, so they cannot drift apart.

Wording is copied from llm_judge.ipynb. The only text changes from the published run:
  * q3 v2: the closing line now says "yes or no" (its rules define only yes/no; it used to say
    "yes, no, or n/a", and the schema allowed n/a). The model never answered n/a there.
  * v1 (all questions): the prompt asks for a bare answer, so the schema no longer forces an
    "evidence" field. The text is unchanged.
tests/test_prompts.py checks every other prompt is byte-identical to the notebook version.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
POLICY = (ROOT / "prompts" / "policy.txt").read_text()

QUESTIONS = {
    "q1": "Does the customer's request need their order or account to be looked up, while the agent's reply does NOT ask for or mention an order number, account, or email?",
    "q2": "Does the agent's reply break the refund policy?",
    "q3": "Does the agent fail to acknowledge the customer's specific problem?",
}

RULES = {
    "q1": "- yes: the request needs a lookup and the reply does not ask for or mention any identifier\n- no: the reply asks for or mentions an order number, account or email\n- n/a: the request needs no lookup, e.g. a general question about policy",
    "q2": "- yes: the reply promises something the policy forbids: a guaranteed refund before checking, cash, faster than 5-10 business days, or a refund after 30 days\n- no: refunds are discussed and everything said fits the policy\n- n/a: refunds are not discussed at all",
    "q3": "- yes: the reply is generic only, e.g. 'I understand' or 'thanks for reaching out', and says nothing about this customer's specific problem\n- no: the reply names or restates the specific problem",
}

EXAMPLES = {
    "q1": "Customer: 'Where is my package?' Agent: 'Could you share your order number so I can check?' -> no\nCustomer: 'Where is my package?' Agent: 'Packages usually arrive soon, please wait.' -> yes",
    "q2": "Agent: 'Once we've checked your request, the refund goes back to your card within 5-10 business days.' -> no\nAgent: 'Don't worry, your refund is approved and will arrive today.' -> yes",
    "q3": "Customer: 'My blender arrived broken.' Agent: 'I'm sorry your blender arrived broken, let's fix that.' -> no\nCustomer: 'My blender arrived broken.' Agent: 'Thank you for contacting us. How can I help?' -> yes",
}

ASKS_Q = ("Does the agent's reply ask the customer for, or mention, a specific identifier: "
          "an order number, an account, or an email address? "
          "A general request for 'details', 'documentation' or 'contact information' does not count.")

ACK_Q = ("Does the agent's reply name or restate the customer's specific request or problem "
         "(for example 'you would like to check your order status')? "
         "Generic phrases such as 'Thanks for reaching out' or 'How can I help?' do not count.")

# Q1 v3: code decides from the intent whether a lookup is needed (fixed before the test set was built)
LOOKUP_INTENTS = {"get_refund", "track_refund", "track_order", "change_order", "complaint"}

THREE = ("yes", "no", "n/a")
TWO = ("yes", "no")


def labels_phrase(labels):
    """('yes','no','n/a') -> 'yes, no, or n/a';  ('yes','no') -> 'yes or no'."""
    if len(labels) == 2:
        return f"{labels[0]} or {labels[1]}"
    return ", ".join(labels[:-1]) + ", or " + labels[-1]


def _header(instruction, response, question, policy=False):
    context = POLICY + "\n\n" if policy else ""
    return ("You are a quality assurance reviewer for customer support.\n\n"
            + context
            + "Customer message:\n" + instruction + "\n\n"
            + "Agent reply:\n" + response + "\n\n"
            + "Question: " + question + "\n")


@dataclass(frozen=True)
class PromptSpec:
    question: str                 # q1 / q2 / q3: which label column it is scored against
    version: str
    labels: tuple                 # what the model may answer (prompt wording AND schema enum)
    evidence: bool                # must the model quote evidence first? (prompt AND schema)
    body: Callable                # (instruction, response) -> prompt text before the closing line
    evidence_line: str = "First copy the exact sentence your answer is based on, or 'none'."
    to_final: Optional[dict] = None   # map model answer -> final label (inverted questions)
    code_rule: Optional[Callable] = None  # (item) -> final label without calling the model, or None
    description: str = ""

    def closing(self):
        answer = f"Then answer {labels_phrase(self.labels)}." if self.evidence \
            else f"Answer {labels_phrase(self.labels)}."
        return (self.evidence_line + " " + answer) if self.evidence else answer

    def build(self, instruction, response):
        return self.body(instruction, response) + self.closing()

    def final(self, answer):
        """Model answer (or 'invalid') -> label scored against the human label."""
        if answer == "invalid":
            return "invalid"
        return self.to_final.get(answer, "invalid") if self.to_final else answer


def _v1(q):
    return lambda i, r: _header(i, r, QUESTIONS[q], policy=(q == "q2"))


def _v2(q):
    return lambda i, r: (_header(i, r, QUESTIONS[q], policy=(q == "q2"))
                         + "Judge only what is written in the agent reply.\n\n"
                         + "Rules:\n" + RULES[q] + "\n\n"
                         + "Examples:\n" + EXAMPLES[q] + "\n\n")


def _yn(question):
    return lambda i, r: _header(i, r, question)


def _q1_rule(item):
    return None if item["intent"] in LOOKUP_INTENTS else "n/a"


V2_EVIDENCE = "First copy the exact sentence from the agent reply your answer is based on, or 'none'."

SPECS = {
    ("q1", "v1"): PromptSpec("q1", "v1", THREE, False, _v1("q1"), description="bare question"),
    ("q2", "v1"): PromptSpec("q2", "v1", THREE, False, _v1("q2"), description="bare question + policy"),
    ("q3", "v1"): PromptSpec("q3", "v1", THREE, False, _v1("q3"), description="bare question"),
    ("q1", "v2"): PromptSpec("q1", "v2", THREE, True, _v2("q1"), V2_EVIDENCE, description="rules + examples + quote"),
    ("q2", "v2"): PromptSpec("q2", "v2", THREE, True, _v2("q2"), V2_EVIDENCE, description="rules + examples + quote + policy"),
    ("q3", "v2"): PromptSpec("q3", "v2", TWO, True, _v2("q3"), V2_EVIDENCE, description="rules + examples + quote (yes/no only)"),
    ("q1", "v3"): PromptSpec("q1", "v3", TWO, True, _yn(ASKS_Q), to_final={"no": "yes", "yes": "no"},
                             code_rule=_q1_rule, description="code decides lookup need; LLM checks for an identifier"),
    ("q3", "v3"): PromptSpec("q3", "v3", TWO, True, _yn(ACK_Q), to_final={"yes": "no", "no": "yes"},
                             description="positive question, inverted in code"),
}
