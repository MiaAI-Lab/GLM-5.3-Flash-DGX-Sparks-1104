"""Run the two-Spark greedy streaming comparison on an idle server."""
import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from statistics import mean


def cases():
    yield "warm", [(0, 12, 0)]
    for i in range(1, 4):
        yield "single", [(i, 256, 0)]
    for start in (4, 8):
        yield "four", [(i, 192, 0) for i in range(start, start + 4)]
    for i in (12, 13):
        yield "long", [(i, 24, 2048)]


def stream(base, model, headers, case):
    i, limit, repeats = case
    prompt = f"Case {i}. " + " blue green red orange" * repeats
    if repeats:
        prompt += " The final code is RIVER7281. Output just that code."
    else:
        prompt += " Write a detailed 2000-word guide to maintaining a garden, beginning with the soil."
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                max_tokens=limit, temperature=0, stream=True,
                stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers)
    start = time.monotonic()
    first = None
    usage = {}
    answer = ""
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError("Stream returned an error")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                chunk = choice.get("delta", {}).get("content") or ""
                if chunk and first is None:
                    first = time.monotonic()
                answer += chunk
    if first is None or not usage.get("completion_tokens"):
        raise RuntimeError("Missing streamed content or completion token count")
    if repeats and answer.strip() != "RIVER7281":
        raise RuntimeError("Unexpected long-prompt answer")
    return dict(ttft=round(first - start, 4), elapsed=round(time.monotonic() - start, 4),
                usage=usage)


def measure(base, model):
    headers = {"Content-Type": "application/json"}
    key = os.getenv("BENCH_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    for label, batch in cases():
        with urllib.request.urlopen(base + "/health", timeout=10) as response:
            health = json.load(response)
        live = health.get("live", {})
        if health.get("requests_running") or live.get("connections") or live.get("waiting"):
            raise RuntimeError("Server busy, retry on an idle instance")
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(lambda case: stream(base, model, headers, case), batch))
        yield label, round(time.monotonic() - start, 4), rows


def summarize(runs):
    if [r[0] for r in runs] != [label for label, _ in cases()]:
        raise ValueError("Incomplete or out-of-order run")
    for label in ("single", "four", "long"):
        batches = [(elapsed, rows) for name, elapsed, rows in runs if name == label]
        samples = [row for _, rows in batches for row in rows]
        tokens = sum(row["usage"]["completion_tokens"] for row in samples)
        seconds = sum(elapsed for elapsed, _ in batches)
        ttft = mean(row["ttft"] for row in samples)
        rate = f"{tokens / seconds:.2f} tok/s, " if label != "long" else ""
        print(f"{label}: {rate}mean TTFT {ttft:.5f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8020")
    parser.add_argument("--model", default="GLM-5.3-Flash")
    parser.add_argument("--summary", type=argparse.FileType("r"), help="Read a saved JSONL run offline")
    args = parser.parse_args()
    if args.summary:
        summarize([json.loads(line) for line in args.summary])
    else:
        for result in measure(args.base.rstrip("/"), args.model):
            print(json.dumps(result), flush=True)
