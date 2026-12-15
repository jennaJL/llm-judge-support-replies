"""Check in code whether the judge's quoted "evidence" really comes from the agent reply.

source_of() returns one of:
  none        the judge wrote 'none' or nothing
  reply       the quote is a substring of the agent reply                (what we asked for)
  reply_stitched  not one substring, but every sentence of it is in the reply (spliced together)
  customer    the quote comes from the customer's message
  policy      the quote comes from the refund policy (Q2)
  prompt      the quote comes from somewhere else in the prompt (question, rules, examples,
              or a pasted block such as "Customer message: ... Agent reply: ...")
  not_found   the quote is in none of the above (paraphrased or invented)

Matching ignores differences in whitespace, curly vs straight quotes, surrounding quote marks
and a trailing '...'. It is otherwise exact and case-sensitive.
"""
import re

SOURCES = ["reply", "reply_stitched", "customer", "policy", "prompt", "not_found", "none"]

_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


def norm(text):
    text = (text or "").translate(_QUOTES)
    return re.sub(r"\s+", " ", text).strip()


def _clean_quote(q):
    q = norm(q)
    q = re.sub(r"(\.\.\.|…)$", "", q).strip()
    while len(q) >= 2 and q[0] in "'\"" and q[-1] in "'\"":
        q = q[1:-1].strip()
    return q


def _sentences(q):
    return [s for s in re.split(r"(?<=[.!?])\s+", q) if len(s.split()) >= 3]


def source_of(evidence, reply, customer, policy="", prompt=""):
    if evidence is None:
        return None
    q = _clean_quote(evidence)
    if q.lower().strip(".") in {"", "none", "n/a"}:
        return "none"
    reply_n, cust_n, pol_n, prompt_n = norm(reply), norm(customer), norm(policy), norm(prompt)
    if q in reply_n:
        return "reply"
    sents = _sentences(q)
    if len(sents) > 1 and all(s in reply_n for s in sents):
        return "reply_stitched"
    if q in cust_n:
        return "customer"
    if pol_n and q in pol_n:
        return "policy"
    if prompt_n and q in prompt_n:
        return "prompt"
    return "not_found"
