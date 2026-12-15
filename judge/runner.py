"""Run the judge on a split and log every call.

  python -m judge.runner --split dev                       # all question/versions
  python -m judge.runner --split test --only q1:v3 q2:v2   # selected prompts
  python -m judge.runner --split dev --resume outputs/runs/dev_20261208T101500Z

Refuses to start unless the split's labels are frozen (python freeze.py <split>) and unchanged.

Writes outputs/runs/<split>_<UTC time>/
  calls.jsonl   one line per item x prompt: the full prompt, schema, raw output, parsed answer,
                evidence and where the quote came from, latency, errors. Items that Q1 v3's code
                rule settles without the model are logged too (called_model = false).
  answers.csv   one row per item x prompt (what judge.score reads)
  meta.json     model, options, model digest, frozen-file hashes, prompt hashes, start/end time
"""
import argparse
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from . import frozen
from .evidence import source_of
from .prompts import POLICY, SPECS
from .schemas import parse, schema_for

ROOT = Path(__file__).resolve().parent.parent
MODEL = "qwen2.5:7b-instruct"
OPTIONS = {"temperature": 0, "seed": 0}
ITEM_FILES = {"dev": "data/labels.xlsx", "test": "data/test_unlabelled.xlsx"}  # the runner never needs labels


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_items(split):
    items = pd.read_excel(ROOT / ITEM_FILES[split], keep_default_na=False)
    return items[["id", "intent", "instruction", "response"]]


def call_model(client, prompt, schema, model, options, retries=2):
    """Returns (raw, latency_s, error). Never raises."""
    err = None
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            r = client.chat(model=model, messages=[{"role": "user", "content": prompt}],
                            format=schema, options=options)
            return r["message"]["content"], round(time.perf_counter() - t0, 3), None
        except Exception as e:  # network / server errors: log and retry
            err = f"{type(e).__name__}: {e}"
            time.sleep(1 + attempt)
    return None, None, err


def run_one(client, spec, item, model, options):
    rec = {"id": int(item["id"]), "question": spec.question, "version": spec.version,
           "model": model, "options": options,
           "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    rule = spec.code_rule(item) if spec.code_rule else None
    if rule is not None:
        rec.update(called_model=False, code_rule=rule, prompt=None, schema=None, raw=None,
                   answer=None, evidence=None, evidence_source=None, judge=rule,
                   latency_s=None, error=None)
        return rec
    prompt = spec.build(item["instruction"], item["response"])
    schema = schema_for(spec)
    raw, latency, error = call_model(client, prompt, schema, model, options)
    answer, evidence = parse(raw, spec) if raw is not None else ("invalid", None)
    rec.update(called_model=True, code_rule=None, prompt=prompt, prompt_sha=sha(prompt), schema=schema,
               raw=raw, answer=answer, evidence=evidence,
               evidence_source=source_of(evidence, item["response"], item["instruction"],
                                         POLICY if spec.question == "q2" else "", prompt),
               judge=spec.final(answer), latency_s=latency, error=error)
    return rec


def model_digest(client, model):
    try:
        info = client.show(model)
        info = info if isinstance(info, dict) else info.model_dump()
        return {"modified_at": str(info.get("modified_at")), "details": info.get("details")}
    except Exception as e:
        return {"error": str(e)}


def run(split, keys=None, client=None, model=MODEL, options=OPTIONS, out_dir=None, resume=None, log=print):
    frozen_entry = frozen.check(split)          # stops here if labels are not frozen / changed
    if client is None:
        import ollama
        client = ollama
    keys = keys or list(SPECS)
    items = load_items(split)

    if resume:
        out = Path(resume)
        meta = json.loads((out / "meta.json").read_text())
        if meta["split"] != split or meta["model"] != model:
            raise SystemExit("resume: split or model differs from the original run")
    else:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = Path(out_dir) if out_dir else ROOT / "outputs" / "runs" / f"{split}_{stamp}"
        out.mkdir(parents=True, exist_ok=False)
        meta = {"split": split, "model": model, "options": options,
                "model_info": model_digest(client, model),
                "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "frozen": frozen_entry, "prompts": [f"{q}:{v}" for q, v in keys],
                "prompts_py_sha": frozen.sha256("judge/prompts.py")}
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    calls = out / "calls.jsonl"
    done = set()
    if calls.exists():
        for line in calls.read_text().splitlines():
            r = json.loads(line)
            done.add((r["id"], r["question"], r["version"]))

    with calls.open("a") as f:
        for _, item in items.iterrows():
            for q, v in keys:
                if (int(item["id"]), q, v) in done:
                    continue
                rec = run_one(client, SPECS[(q, v)], item, model, options)
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
            log(f"done item {item['id']}")

    recs = [json.loads(line) for line in calls.read_text().splitlines()]
    cols = ["id", "question", "version", "called_model", "answer", "judge", "evidence_source", "error"]
    answers = pd.DataFrame(recs)[cols].sort_values(["question", "version", "id"])
    answers.to_csv(out / "answers.csv", index=False)
    meta["finished"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    meta["n_calls"] = int(answers["called_model"].sum())
    meta["n_errors"] = int(answers["error"].notna().sum())
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log(f"wrote {out}  ({meta['n_calls']} model calls, {meta['n_errors']} errors)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--only", nargs="*", help="e.g. q1:v3 q2:v2 (default: all)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--resume", help="run directory to continue")
    args = ap.parse_args()
    keys = [tuple(k.split(":")) for k in args.only] if args.only else None
    unknown = [k for k in (keys or []) if k not in SPECS]
    if unknown:
        raise SystemExit(f"unknown prompts {unknown}; known: {[f'{q}:{v}' for q, v in SPECS]}")
    run(args.split, keys, model=args.model, resume=args.resume)


if __name__ == "__main__":
    main()
