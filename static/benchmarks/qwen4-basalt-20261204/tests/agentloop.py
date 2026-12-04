#!/usr/bin/env python3
"""Agentic checks for a lane. Usage: agentloop.py PORT
1. Thinking default: the same question with no kwargs, thinking on, thinking off.
2. Multi-turn tool loop, the way an OpenAI-SDK client drives it (assistant messages
   are echoed back without reasoning_content).
3. Plain multi-turn chat, context retention."""
import os
LANE_HOST = os.environ.get("LANE_HOST", "127.0.0.1")          # another machine: LANE_HOST=its address
LANE_MODEL = os.environ.get("LANE_MODEL", "qwen3.8-flash-next")  # served name of the lane under test
import json, sys, time, urllib.request

port = sys.argv[1]
url = f"http://{LANE_HOST}:{port}/v1/chat/completions"

def post(messages, **kw):
    body = {"model": LANE_MODEL, "messages": messages, "temperature": 0}
    body.update(kw)
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    return r["choices"][0], r["usage"]

Q = "A bat and a ball cost 1.10 euro in total. The bat costs 1.00 euro more than the ball. How much does the ball cost? End with 'Answer: <number> euro'."
print("== 1. thinking default ==")
for label, kw in (("no kwargs", {}), ("enable_thinking=true", {"chat_template_kwargs": {"enable_thinking": True}}),
                  ("enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}})):
    t0 = time.time()
    ch, u = post([{"role": "user", "content": Q}], max_tokens=3000, **kw)
    m = ch["message"]
    rc = m.get("reasoning_content")
    print(f"  {label:24s} finish={ch['finish_reason']:6s} completion_tokens={u['completion_tokens']:5d} "
          f"reasoning_chars={len(rc) if rc else 0:5d} content={(m.get('content') or '').strip()[-28:]!r} ({time.time()-t0:.1f}s)")

TOOLS = [
    {"type": "function", "function": {"name": "lookup_order", "description": "Look up an order by id. Returns JSON with city and total.",
                                       "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "add", "description": "Add two integers.",
                                       "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                                       "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
]
def tool(name, args):
    if name == "lookup_order":
        return {"order_id": args.get("order_id"), "city": "Torino", "total": 55, "status": "shipped"} if args.get("order_id") == "ORD-42" else {"error": "not found"}
    if name == "add":
        return {"result": int(args["a"]) + int(args["b"])}
    if name == "get_weather":
        return {"city": args.get("city"), "temp_c": 12, "sky": "light rain"} if args.get("city", "").lower() == "torino" else {"error": "unknown city"}
    return {"error": "unknown tool"}

TASK = ("Look up order ORD-42. Then add the order total to 7 times 3. Then get the weather for the order's city. "
        "Finish with one line: 'RESULT: <number>, <sky>'. Take one step at a time.")
for label, kw in (("default kwargs", {}), ("enable_thinking=true", {"chat_template_kwargs": {"enable_thinking": True}})):
    print(f"== 2. tool loop, {label} ==")
    msgs = [{"role": "user", "content": TASK}]
    calls, ok = [], None
    for step in range(8):
        ch, u = post(msgs, tools=TOOLS, max_tokens=3000, **kw)
        m = ch["message"]
        tcs = m.get("tool_calls") or []
        if not tcs:
            content = (m.get("content") or "").strip()
            ok = ("RESULT: 76" in content) and ("light rain" in content)
            print(f"  final after {step} steps, {len(calls)} tool calls: {content[-90:]!r} -> {'PASS' if ok else 'FAIL'}")
            break
        am = {"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs}   # no reasoning_content, like an OpenAI-SDK client
        msgs.append(am)
        for tc in tcs:
            args = json.loads(tc["function"]["arguments"] or "{}")
            calls.append((tc["function"]["name"], args))
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(tool(tc["function"]["name"], args))})
    else:
        print(f"  did not finish in 8 steps; calls={calls}")
    want = [("lookup_order", {"order_id": "ORD-42"}), ("add", {"a": 55, "b": 21}), ("get_weather", {"city": "Torino"})]
    print(f"  calls: {calls}")
    print(f"  call sequence {'PASS' if calls == want else 'DIFFERS'} (expected {want})")

print("== 3. plain multi-turn chat ==")
msgs = []
for q, want in (("Remember these three codes: ALPHA=17, BRAVO=23, CHARLIE=41. Reply only OK.", "OK"),
                ("What is BRAVO plus CHARLIE? Number only.", "64"),
                ("And ALPHA times 2? Number only.", "34"),
                ("Which code had value 23? Name only.", "BRAVO")):
    msgs.append({"role": "user", "content": q})
    ch, u = post(msgs, max_tokens=600)
    a = (ch["message"].get("content") or "").strip()
    hit = want.lower() in a.lower()
    print(f"  Q: {q[:44]:44s} A: {a[:40]!r} {'PASS' if hit else 'FAIL'}")
    msgs.append({"role": "assistant", "content": a})
