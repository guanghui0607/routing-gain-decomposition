#!/usr/bin/env python3
"""Repeated generation (PLAN.md): every (question, model, generation g = 0..9) via Bedrock Converse, model
default temperature, maxTokens 16000. Appends one JSON line per call to results.jsonl, resumable: calls
already present are skipped. Records text, stopReason (truncation is never hidden), token usage, latency,
and retries (≤ 5, exponential backoff); persistent failures are recorded with error, not as wrong answers.
Usage: gen.py questions.jsonl results.jsonl [--pilot] [--workers 96]"""
import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config

MODELS = {
    "claude-sonnet-4.5": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "claude-haiku-4.5": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "gpt-5.4": "us.openai.gpt-5.4",
    "gpt-oss-120b": "openai.gpt-oss-120b-1:0",
    "gpt-oss-20b": "openai.gpt-oss-20b-1:0",
    "deepseek-r1": "us.deepseek.r1-v1:0",
    "deepseek-v3.2": "deepseek.v3.2",
    "qwen3-235b-2507": "qwen.qwen3-235b-a22b-2507-v1:0",
    "qwen3-next-80b": "qwen.qwen3-next-80b-a3b",
    "qwen3-32b": "qwen.qwen3-32b-v1:0",
    "glm-5": "zai.glm-5",
    "kimi-k3": "us.moonshotai.kimi-k3",
    "mistral-large-3": "mistral.mistral-large-3-675b-instruct",
}
G = 10
MAX_TOKENS = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions"); ap.add_argument("results")
    ap.add_argument("--pilot", action="store_true"); ap.add_argument("--workers", type=int, default=96)
    a = ap.parse_args()
    qs = [json.loads(l) for l in open(a.questions)]
    if a.pilot:
        qs = [q for q in qs if q["pilot"]]
    done = set()
    try:
        for l in open(a.results):
            r = json.loads(l)
            if "error" not in r:
                done.add((r["qid"], r["model"], r["g"]))
    except FileNotFoundError:
        pass
    todo = [(q, m, g) for q in qs for m in MODELS for g in range(G) if (q["qid"], m, g) not in done]
    random.Random(0).shuffle(todo)                   # spread load across models
    print(f"{len(todo)} calls to make ({len(done)} done)", flush=True)
    client = boto3.client("bedrock-runtime", region_name="us-west-2",
                          config=Config(read_timeout=900, retries={"max_attempts": 2}, max_pool_connections=a.workers + 8))
    lock = threading.Lock()
    out = open(a.results, "a")
    n = [0]

    def call(item):
        q, m, g = item
        rec = {"qid": q["qid"], "task": q["task"], "model": m, "g": g}
        for k in range(5):
            t = time.time()
            try:
                r = client.converse(modelId=MODELS[m], messages=[{"role": "user", "content": [{"text": q["prompt"]}]}],
                                    inferenceConfig={"maxTokens": MAX_TOKENS})
                blocks = r["output"]["message"]["content"]
                rec.update(text="".join(b.get("text", "") for b in blocks),
                           reasoning_present=any("reasoningContent" in b for b in blocks),
                           stop_reason=r["stopReason"], in_tok=r["usage"]["inputTokens"],
                           out_tok=r["usage"]["outputTokens"], latency=time.time() - t, attempts=k + 1)
                rec.pop("error", None)
                break
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                time.sleep(min(60, 2 ** k + random.random()))
        with lock:
            out.write(json.dumps(rec) + "\n"); out.flush()
            n[0] += 1
            if n[0] % 200 == 0:
                print(f"  {n[0]}/{len(todo)} {time.strftime('%H:%M:%S')}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(call, todo))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
