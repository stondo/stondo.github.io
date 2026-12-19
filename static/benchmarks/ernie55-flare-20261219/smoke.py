"""Smoke test for an OpenAI-compatible lane: exact answers (thinking on), streaming decode rate, cold prefill."""
import json, random, sys, time, urllib.request

BASE, MODEL = sys.argv[1], sys.argv[2]


def stream(messages, max_tokens, **kw):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, **kw}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; content = []; reasoning = []; usage = {}; finish = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                piece = delta.get("content") or ""
                rpiece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (piece or rpiece) and first is None:
                    first = time.time()
                content.append(piece); reasoning.append(rpiece)
                finish = c.get("finish_reason") or finish
    end = time.time()
    n = usage.get("completion_tokens", 0)
    return {"content": "".join(content), "reasoning": "".join(reasoning), "ttft": (first or end) - t0,
            "decode_tps": n / max(end - (first or end), 1e-6), "usage": usage, "finish": finish}


cases = [
    ("What is 37*43? Reply with just the number.", "1591"),
    ("Qual è la capitale dell'Australia? Rispondi con una sola parola.", "canberra"),
    ("How many letters 'r' are in the word 'strawberry'? Reply with just the digit.", "3"),
    ("A train leaves at 9:40 and travels 2 h 35 min, stops 25 min, then travels 1 h 50 min. Arrival time in 24h HH:MM? End with 'Answer: HH:MM'.", "14:30"),
]
fails = 0
for q, want in cases:
    r = stream([{"role": "user", "content": q}], 8192)
    ok = want in r["content"].lower()
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} want={want!r} content={r['content'].strip()[-80:]!r} reasoning_chars={len(r['reasoning'])} "
          f"finish={r['finish']} tokens={r['usage'].get('completion_tokens')} decode={r['decode_tps']:.0f} t/s")

for label, q in [("prose", "Explain in about 400 words how a B-tree differs from a binary search tree and why databases use it."),
                 ("code", "Write a complete Python implementation of an LRU cache class with get/put, O(1) operations, type hints and docstrings. Code only.")]:
    r = stream([{"role": "user", "content": q}], 2048, chat_template_kwargs={"enable_thinking": False})
    print(f"decode {label}: {r['usage'].get('completion_tokens')} tok @ {r['decode_tps']:.0f} t/s (ttft {r['ttft']:.2f}s)")
print(r["content"][:300])

txt = f"Run {random.randint(0, 10**9)}. " + " ".join(f"Item {i}: the quick brown fox jumps over the lazy dog number {i}." for i in range(2400))
r = stream([{"role": "user", "content": txt + "\n\nWhat is the number of the last item? Reply with just the number."}], 64,
           chat_template_kwargs={"enable_thinking": False})
pt = r["usage"].get("prompt_tokens", 0)
print(f"prefill: {pt} prompt tok, ttft {r['ttft']:.2f}s -> {pt / r['ttft']:.0f} tok/s | answer {r['content'].strip()!r}")
sys.exit(1 if fails or "2399" not in r["content"] else 0)
