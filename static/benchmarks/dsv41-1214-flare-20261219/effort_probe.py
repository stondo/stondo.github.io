import json, sys, urllib.request, urllib.error
U = sys.argv[1] + "/v1/chat/completions"; MODEL = sys.argv[2]
def go(label, extra):
    body = {"model": MODEL, "messages": [{"role": "user", "content": "What is 17*23? Reply with just the number."}], "max_tokens": 4000, **extra}
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300))
        m = r["choices"][0]["message"]; rc = m.get("reasoning_content") or m.get("reasoning") or ""
        print(f"{label:45s} OK content={m.get('content')!r} reasoning_chars={len(rc)} ctok={r['usage']['completion_tokens']}")
    except urllib.error.HTTPError as e:
        print(f"{label:45s} HTTP {e.code}: {e.read()[:220]!r}")
go("none", {})
for eff in ["low", "medium", "high", "xhigh", "max"]:
    go(f"reasoning_effort={eff}", {"reasoning_effort": eff})
go("ctk thinking:true effort:high (battery T4)", {"chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}})
go("ctk reasoning_effort:75", {"chat_template_kwargs": {"reasoning_effort": 75}})
go("ctk enable_thinking:false", {"chat_template_kwargs": {"enable_thinking": False}})
go("ctk thinking:false", {"chat_template_kwargs": {"thinking": False}})
