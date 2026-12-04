#!/usr/bin/env python3
"""Pragmatic lane tests: longreq / speed / toolcall. Usage:
   tests.py longreq PORT NTOKENS
   tests.py speed PORT
   tests.py toolcall PORT"""
import os
LANE_HOST = os.environ.get("LANE_HOST", "127.0.0.1")          # another machine: LANE_HOST=its address
LANE_MODEL = os.environ.get("LANE_MODEL", "qwen3.8-flash-next")  # served name of the lane under test
import json, sys, time, urllib.request, concurrent.futures as cf

PORT = sys.argv[2] if len(sys.argv) > 2 else "8002"
URL = f"http://{LANE_HOST}:{PORT}/v1/chat/completions"

def post(body, timeout=3600):
    r = json.load(urllib.request.urlopen(
        urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout))
    return r

def longreq(n):
    filler = "the quick brown fox jumps over the lazy dog while counting prime numbers carefully "
    n_lines = int(n / 21) + 10
    prompt = "".join(f"Line {i}: {filler}" for i in range(n_lines))
    t0 = time.time()
    r = post({"model": LANE_MODEL,
              "messages": [{"role": "user", "content": prompt + "\n\nWhat is the number of the last line above? Answer with just the number."}],
              "max_tokens": 64, "temperature": 0})
    el = time.time() - t0
    u = r["usage"]
    m = r["choices"][0]["message"]
    print(f"longreq: OK in {el:.0f}s | prompt_tokens={u['prompt_tokens']} completion={u['completion_tokens']}")
    print("  content:", repr((m.get("content") or "")[:160]))
    print("  reasoning:", repr((m.get("reasoning_content") or "")[:160]))

def speed():
    prompt = "Explain the difference between a binary heap and a pairing heap for priority queues, with complexity tables. " * 12
    def run(i):
        body = {"model": LANE_MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 256, "temperature": 0.7}
        t0 = time.time(); r = post(body, 600); return r["usage"]["completion_tokens"], time.time() - t0
    run(0)  # warmup
    for c in (1, 2, 4, 8):
        with cf.ThreadPoolExecutor(c) as ex:
            t0 = time.time(); res = list(ex.map(run, range(c * 2)))
        el = time.time() - t0
        toks = sum(x[0] for x in res)
        print(f"c={c}: {toks/el:6.1f} tok/s aggregate, {el:5.1f}s wall")

def toolcall():
    r = post({"model": LANE_MODEL,
              "messages": [{"role": "user", "content": "What is 27 times 43? You MUST call the multiply tool."}],
              "tools": [{"type": "function", "function": {"name": "multiply", "description": "Multiply two integers",
                          "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}],
              "tool_choice": "required", "max_tokens": 512}, 600)
    tc = r["choices"][0]["message"].get("tool_calls") or []
    print("toolcall:", [(t["function"]["name"], t["function"]["arguments"]) for t in tc])

cmd = sys.argv[1]
if cmd == "longreq": longreq(int(sys.argv[3]))
elif cmd == "speed": speed()
elif cmd == "toolcall": toolcall()
