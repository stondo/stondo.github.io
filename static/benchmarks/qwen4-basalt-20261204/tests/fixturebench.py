#!/usr/bin/env python3
"""Replay the two published basalt-bench decode prompts through a server's chat API, plus one
structured-output prompt, with the same settings for every engine. Thinking is off.
Usage: fixturebench.py PORT LABEL       Env: LANE_HOST (default 127.0.0.1), LANE_MODEL.
The two prompts and the settings follow basalt-bench's fixtures (docs and data/bench):
conv and prose run at temperature 0.6 for 1200 tokens. basalt-bench feeds token ids straight
to the engine in a fresh process; this goes through the server, so its numbers sit a little
below a basalt-bench run of the same pack."""
import json, os, statistics, sys, time, urllib.request

port, label = sys.argv[1], sys.argv[2]
host = os.environ.get("LANE_HOST", "127.0.0.1")
model = os.environ["LANE_MODEL"]
url = f"http://{host}:{port}/v1/chat/completions"

FIXTURES = [
    ("conv ", "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.", 0.6),
    ("prose", "Write an essay on the Odyssey.", 0.6),
    ("json ", "Return a JSON array of 40 objects. Each object has the keys id (an integer), name (a string), "
              "tags (an array of three strings) and score (a number from 0 to 1). Output only the JSON array.", 0.0),
]

def run(prompt, temperature, runs):
    rates, toks = [], []
    for _ in range(runs):
        body = {"model": model, "temperature": temperature, "max_tokens": 1200, "stream": True,
                "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": prompt}]}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time(); t_first = t_last = None; n = 0; usage = None
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])
                usage = d.get("usage") or usage
                for ch in d.get("choices", []):
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        now = time.time()
                        t_first = now if t_first is None else t_first
                        t_last = now
                        n += 1
        tokens = (usage or {}).get("completion_tokens") or n
        rates.append(tokens / (t_last - t_first)); toks.append(tokens)
    return statistics.mean(rates), min(toks), max(toks)

runs = 3
for name, prompt, temp in FIXTURES:
    rate, lo, hi = run(prompt, temp, runs)
    print(f"[{label}] {name}: {rate:6.1f} tok/s decode ({runs} runs of {lo}-{hi} tokens, temperature {temp})")
