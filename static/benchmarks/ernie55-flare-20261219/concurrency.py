import json, sys, time, urllib.request, concurrent.futures as cf
BASE, MODEL = sys.argv[1], sys.argv[2]
Q = "Write a complete Python implementation of an LRU cache class with get/put, O(1) operations, type hints and docstrings. Code only."
P = "Explain in about 400 words how a B-tree differs from a binary search tree and why databases use it."
def one(i, q):
    body = {"model": MODEL, "messages": [{"role": "user", "content": f"[{i}] " + q}], "max_tokens": 700,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["usage"]["completion_tokens"]
for label, q in (("code", Q), ("prose", P)):
    for c in (1, 4, 8, 16):
        t0 = time.time()
        with cf.ThreadPoolExecutor(c) as ex:
            toks = list(ex.map(lambda i: one(i, q), range(c)))
        dt = time.time() - t0
        print(f"{label} C={c}: {sum(toks)} tok in {dt:.1f}s -> {sum(toks)/dt:.0f} tok/s total, {sum(toks)/dt/c:.0f} per stream")
