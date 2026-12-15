"""JSON schemas for Ollama structured output, generated from the PromptSpec.

The prompt's closing line and the schema come from the same two fields (labels, evidence),
so a prompt that asks for "yes or no" can never get a schema that allows "n/a",
and a prompt that asks for a bare answer never gets a forced "evidence" field.
"""
import json
import re


def schema_for(spec):
    props, required = {}, []
    if spec.evidence:
        props["evidence"] = {"type": "string"}      # listed first: the model quotes before it answers
        required.append("evidence")
    props["answer"] = {"type": "string", "enum": list(spec.labels)}
    required.append("answer")
    return {"type": "object", "properties": props, "required": required}


def parse(raw, spec):
    """Raw model output -> (answer, evidence). answer is 'invalid' if it breaks the schema."""
    try:
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    except Exception:
        return "invalid", None
    answer = str(data.get("answer", "")).strip().lower()
    if answer not in spec.labels:
        answer = "invalid"
    evidence = data.get("evidence") if spec.evidence else None
    if spec.evidence and not isinstance(evidence, str):
        answer = "invalid"
    return answer, evidence
