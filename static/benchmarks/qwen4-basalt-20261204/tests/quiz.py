#!/usr/bin/env python3
"""30-question deterministic sanity quiz (greedy, non-thinking). Usage: quiz.py PORT LABEL"""
import os
LANE_HOST = os.environ.get("LANE_HOST", "127.0.0.1")          # another machine: LANE_HOST=its address
LANE_MODEL = os.environ.get("LANE_MODEL", "qwen3.8-flash-next")  # served name of the lane under test
import json, sys, time, urllib.request, re, concurrent.futures as cf
port, label = sys.argv[1], sys.argv[2]
url = f"http://{LANE_HOST}:{port}/v1/chat/completions"
Q = [
 ("What is 17*23? Answer with the number only.", ["391"]),
 ("What is 144/12? Answer with the number only.", ["12"]),
 ("If a train travels 60 km in 45 minutes, what is its speed in km/h? Number only.", ["80"]),
 ("What is the capital of Australia? City name only.", ["canberra"]),
 ("What is the chemical symbol for gold? Symbol only.", ["au"]),
 ("How many legs does a spider have? Number only.", ["8"]),
 ("What is 2^10? Number only.", ["1024"]),
 ("Reverse the string 'abcdef' and answer with the result only.", ["fedcba"]),
 ("What is the next number in the sequence 2, 6, 18, 54? Number only.", ["162"]),
 ("What Python built-in function returns the length of a list? Name only.", ["len"]),
 ("What does SQL stand for? Answer in three words.", ["structured query language"]),
 ("What is 15% of 200? Number only.", ["30"]),
 ("Which planet is known as the Red Planet? Name only.", ["mars"]),
 ("What is the square root of 289? Number only.", ["17"]),
 ("What is 13 in binary? Digits only.", ["1101"]),
 ("How many bits are in a byte? Number only.", ["8"]),
 ("In what year did World War II end? Year only.", ["1945"]),
 ("What is the largest prime number less than 20? Number only.", ["19"]),
 ("Convert 100 degrees Celsius to Fahrenheit. Number only.", ["212"]),
 ("What is the factorial of 6? Number only.", ["720"]),
 ("What does print(sorted([3,1,2])) output in Python? Output only.", ["[1, 2, 3]", "[1,2,3]"]),
 ("What is len('hello') + len('world') in Python? Number only.", ["10"]),
 ("What is 7 choose 2? Number only.", ["21"]),
 ("What is the greatest common divisor of 48 and 180? Number only.", ["12"]),
 ("Solve for x: 3x + 9 = 24. Answer with x only.", ["5"]),
 ("What is the third planet from the Sun? Name only.", ["earth"]),
 ("What is 5! - 3! ? Number only.", ["114"]),
 ("What is the HTTP status code for 'Not Found'? Number only.", ["404"]),
 ("Which language is primarily spoken in Brazil? Language only.", ["portuguese"]),
 ("A shop sells pens at 3 for 1.50 euro. How much do 10 pens cost? Number only.", ["5"]),
]
def norm(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())
def ask(q):
    body = {"model": LANE_MODEL, "messages": [{"role": "user", "content": q}],
            "max_tokens": 32, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    return (r["choices"][0]["message"].get("content") or "").strip()
t0 = time.time()
with cf.ThreadPoolExecutor(10) as ex:
    answers = list(ex.map(ask, [q for q, _ in Q]))
ok, fails = 0, []
for (q, exp), a in zip(Q, answers):
    hit = any(norm(e) in norm(a) for e in exp)
    ok += hit
    if not hit: fails.append((q[:60], a[:50], exp))
print(f"[{label}] quiz: {ok}/{len(Q)} correct in {time.time()-t0:.0f}s")
for f in fails: print("   FAIL:", f)
