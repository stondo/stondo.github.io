#!/usr/bin/env python3
"""Needle-in-haystack retrieval at long context. Usage: needle.py PORT NTOKENS [POSITION]
Needle placed at POSITION fraction of the context (default 0.02 = near the start)."""
import os
LANE_HOST = os.environ.get("LANE_HOST", "127.0.0.1")          # another machine: LANE_HOST=its address
LANE_MODEL = os.environ.get("LANE_MODEL", "qwen3.8-flash-next")  # served name of the lane under test
import json, sys, time, urllib.request

port, n = sys.argv[1], int(sys.argv[2])
pos = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
url = f"http://{LANE_HOST}:{port}/v1/chat/completions"
code = f"NEEDLE-{n}-{int(pos*100)}-" + "XK47"
filler = "The quick brown fox jumps over the lazy dog while counting prime numbers carefully. "
per_line = 21
n_lines = int(n / per_line)
needle_line = max(1, int(n_lines * pos))
lines = []
for i in range(n_lines):
    lines.append(f"Line {i}: {filler}")
    if i == needle_line:
        lines.append(f"IMPORTANT SECRET: the access code is {code}. Remember it.\n")
prompt = "".join(lines) + f"\n\nQuestion: what is the SECRET access code mentioned earlier in the text? Reply with the code only, nothing else."
body = {"model": LANE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 48, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}}
t0 = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
el = time.time() - t0
ch = r["choices"][0]
m = ch["message"]
content = (m.get("content") or "")
print(f"port {port} n~{n} pos={pos}: {r['usage']['prompt_tokens']} prompt tok, {el:.0f}s, finish={ch['finish_reason']}")
print(f"  answer: {content.strip()[:120]!r}")
print(f"  needle found: {'PASS' if code in content else 'FAIL'}  (expected {code})")
