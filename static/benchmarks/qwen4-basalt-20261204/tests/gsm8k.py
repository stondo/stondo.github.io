#!/usr/bin/env python3
"""GSM8K accuracy for a lane, thinking on (the lane's default), greedy, exact-number matching.
Usage: gsm8k.py PORT LABEL [N=200] [WORKERS=4]
  writes /tmp/opencode/gsm8k-LABEL.json (per-problem results, for a paired comparison)
  gsm8k.py compare LABEL_A LABEL_B   prints the paired outcome table of two saved runs
Env: LANE_HOST (default 127.0.0.1), LANE_MODEL."""
import json, math, os, re, sys, threading, time, urllib.request, urllib.error

HERE = "/tmp/opencode"
URL = ("https://raw.githubusercontent.com/openai/grade-school-math/master/"
       "grade_school_math/data/test.jsonl")

def dataset():
    path = f"{HERE}/gsm8k-test.jsonl"
    if not os.path.exists(path):
        data = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "curl/8"}), timeout=60).read()
        open(path, "wb").write(data)
    return [json.loads(l) for l in open(path) if l.strip()]

def run(port, label, n, workers):
    host = os.environ.get("LANE_HOST", "127.0.0.1"); model = os.environ["LANE_MODEL"]
    probs = dataset()[:n]
    out = [None] * len(probs)
    def one(i):
        q = probs[i]["question"]
        gold = probs[i]["answer"].split("####")[-1].replace(",", "").strip()
        body = {"model": model, "temperature": 0, "max_tokens": 3072,
                "messages": [{"role": "user", "content": q + "\n\nSolve it step by step. End with a last line of the form 'Final answer: <number>'."}]}
        req = urllib.request.Request(f"http://{host}:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time()
        try:
            r = json.load(urllib.request.urlopen(req, timeout=3600))
        except urllib.error.HTTPError as e:
            out[i] = {"gold": gold, "pred": None, "ok": False, "tokens": 0, "err": f"HTTP {e.code}", "s": time.time() - t0}; return
        ch = r["choices"][0]; m = ch["message"]
        content = (m.get("content") or "").strip()
        nums = re.findall(r"-?\d[\d,]*\.?\d*", content)
        pred = nums[-1].replace(",", "") if nums else None
        ok = pred is not None and math.isclose(float(pred), float(gold), rel_tol=1e-6, abs_tol=1e-6)
        out[i] = {"gold": gold, "pred": pred, "ok": ok, "tokens": r["usage"]["completion_tokens"],
                  "finish": ch["finish_reason"], "err": None, "s": time.time() - t0}
    lock = threading.Semaphore(workers)
    def guarded(i):
        with lock:
            one(i)
    t0 = time.time()
    ts = [threading.Thread(target=guarded, args=(i,)) for i in range(len(probs))]
    [t.start() for t in ts]; [t.join() for t in ts]
    wall = time.time() - t0
    json.dump(out, open(f"{HERE}/gsm8k-{label}.json", "w"))
    k = sum(x["ok"] for x in out); N = len(out)
    p = k / N; ci = 1.96 * math.sqrt(p * (1 - p) / N)
    errs = [x for x in out if x["err"]]; cut = [x for x in out if x["finish"] == "length"]
    print(f"[{label}] GSM8K first {N}: {k}/{N} = {100*p:.1f}% (+/- {100*ci:.1f})  "
          f"mean {statistics_mean(x['tokens'] for x in out):.0f} completion tokens, {wall:.0f} s wall, "
          f"{len(cut)} cut by max_tokens, {len(errs)} request errors")

def statistics_mean(xs):
    xs = list(xs); return sum(xs) / len(xs)

def compare(la, lb):
    a = json.load(open(f"{HERE}/gsm8k-{la}.json")); b = json.load(open(f"{HERE}/gsm8k-{lb}.json"))
    both = sum(x["ok"] and y["ok"] for x, y in zip(a, b))
    ao = sum(x["ok"] and not y["ok"] for x, y in zip(a, b)); bo = sum(y["ok"] and not x["ok"] for x, y in zip(a, b))
    neither = sum(not x["ok"] and not y["ok"] for x, y in zip(a, b))
    print(f"paired over {len(a)} problems  ({la} vs {lb}):  both right {both}, only {la} {ao}, only {lb} {bo}, both wrong {neither}")
    d = ao - bo; se = math.sqrt(ao + bo) if ao + bo else float("nan")
    print(f"    difference {d:+d} problems; with only the {ao+bo} disagreements counted, standard error {se:.1f}" if ao + bo else "    no disagreements")

if sys.argv[1] == "compare":
    compare(sys.argv[2], sys.argv[3])
else:
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200, int(sys.argv[4]) if len(sys.argv) > 4 else 4)
