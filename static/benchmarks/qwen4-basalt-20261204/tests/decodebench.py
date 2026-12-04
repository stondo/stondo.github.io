#!/usr/bin/env python3
"""Decode speed as a user sees it: time to first token, then tokens per second while streaming.
Usage: decodebench.py PORT LABEL [PREFIX_TOKENS=100000] [RUNS=5]
Env: LANE_HOST (default 127.0.0.1), LANE_MODEL (served name).
Short test: one 1-line prompt, 768 generated tokens, RUNS times, mean and standard deviation.
Long test: a prompt of about PREFIX_TOKENS, then a few hundred generated tokens. The time to the
first token is the prefill; the rate after it is the decode speed at that context length."""
import json, os, sys, time, urllib.request, statistics

port, label = sys.argv[1], sys.argv[2]
prefix_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 100000
runs = int(sys.argv[4]) if len(sys.argv) > 4 else 5
host = os.environ.get("LANE_HOST", "127.0.0.1")
model = os.environ["LANE_MODEL"]
url = f"http://{host}:{port}/v1/chat/completions"
FILLER = "The quick brown fox jumps over the lazy dog while counting prime numbers carefully. "

def stream(messages, max_tokens):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; n = 0; usage = None; finish = None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for ch in d.get("choices", []):
                finish = ch.get("finish_reason") or finish
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    now = time.time()
                    t_first = now if t_first is None else t_first
                    t_last = now
                    n += 1
    toks = (usage or {}).get("completion_tokens") or n
    ptoks = (usage or {}).get("prompt_tokens")
    return {"t0": t0, "t_first": t_first, "t_last": t_last, "tokens": toks, "prompt_tokens": ptoks,
            "finish": finish, "counted_deltas": n, "usage_seen": usage is not None}

SHORT = [{"role": "user", "content": "Write a clear, detailed essay of about 700 words on how the Roman "
                                       "Republic grew from one city into a power around the Mediterranean Sea. Use paragraphs."}]
rates, ttfts, lens, stops, usage_seen = [], [], [], set(), None
for _ in range(runs):
    r = stream(SHORT, 768)
    usage_seen = r["usage_seen"]
    rates.append(r["tokens"] / (r["t_last"] - r["t_first"]))
    ttfts.append(r["t_first"] - r["t0"]); lens.append(r["tokens"]); stops.add(r["finish"])
print(f"[{label}] short prompt: ttft {statistics.mean(ttfts):.2f} s, decode {statistics.mean(rates):.1f} tok/s "
      f"(sd {statistics.stdev(rates) if runs > 1 else 0:.1f}, {runs} runs of {min(lens)}-{max(lens)} tokens, finish {sorted(x or 'none' for x in stops)}, "
      f"usage in stream: {'yes' if usage_seen else 'no, deltas counted'})")

if prefix_tokens > 0:
    lines = int(prefix_tokens / 21) + 10
    prompt = "".join(f"Line {i}: {FILLER}" for i in range(lines))
    prompt += ("\n\nThe text above repeats one sentence many times. In about 400 words, explain why repetition "
               "is used in language-model benchmarks, then list three synonyms of the word 'carefully'.")
    r = stream([{"role": "user", "content": prompt}], 900)
    prefill = r["t_first"] - r["t0"]; decode = r["t_last"] - r["t_first"]
    pt = r["prompt_tokens"]
    print(f"[{label}] long prompt ({pt} tokens): first token after {prefill:.1f} s ({(pt or 0)/prefill/1000:.1f}K tok/s prefill), "
          f"then {r['tokens']/decode:.1f} tok/s decode over {r['tokens']} tokens ({decode:.1f} s)")
