#!/usr/bin/env python3
"""24 multi-step word problems with exact answers, thinking on, greedy.
Usage: hardquiz.py PORT LABEL  -- same prompts on two lanes = quality A/B."""
import os
LANE_HOST = os.environ.get("LANE_HOST", "127.0.0.1")          # another machine: LANE_HOST=its address
LANE_MODEL = os.environ.get("LANE_MODEL", "qwen3.8-flash-next")  # served name of the lane under test
import json, re, sys, time, urllib.request, concurrent.futures as cf

port, label = sys.argv[1], sys.argv[2]
url = f"http://{LANE_HOST}:{port}/v1/chat/completions"

Q = [
 ("A bakery sells 24 cupcakes per tray. On Monday it baked 7 trays and sold all but 13 cupcakes. On Tuesday it baked 5 trays and sold all but 6. How many cupcakes were sold in total over the two days? End with 'Answer: <number>'.", [r"\b269\b"]),
 ("A train leaves at 9:40 and travels for 2 hours 35 minutes, then stops for 25 minutes, then travels another 1 hour 50 minutes. At what time does it arrive? End with 'Answer: HH:MM' in 24-hour format.", [r"14[:.]30"]),
 ("A rectangle's length is 3 more than twice its width. Its perimeter is 66 cm. What is its area in cm^2? End with 'Answer: <number>'.", [r"\b230\b"]),
 ("Sarah has 3 times as many marbles as Tom. After she gives Tom 14 marbles, they have the same number. How many marbles did Sarah have at first? End with 'Answer: <number>'.", [r"\b42\b"]),
 ("A store applies a 20% discount and then an additional 10% off the discounted price. What single discount percentage is that overall? End with 'Answer: <number> %' to one decimal place.", [r"\b28(?:\.0)?\s*%"]),
 ("If 5 machines take 8 hours to make 400 widgets, how many hours do 8 machines take to make 800 widgets, at the same rate per machine? End with 'Answer: <number>'.", [r"\b10\b"]),
 ("A jar contains red and blue marbles in the ratio 3:5. There are 40 more blue marbles than red ones. How many marbles are there in total? End with 'Answer: <number>'.", [r"\b160\b"]),
 ("What is the sum of all integers from 1 to 200 that are divisible by 6? End with 'Answer: <number>'.", [r"\b3,?366\b"]),
 ("A car travels 150 km at 50 km/h and returns the same distance at 75 km/h. What is the average speed for the whole round trip in km/h? End with 'Answer: <number>'.", [r"\b60\b"]),
 ("The digits of a two-digit number sum to 11. Reversing the digits gives a number 27 less than the original. What is the original number? End with 'Answer: <number>'.", [r"\b74\b"]),
 ("A water tank is 40% full. Adding 90 litres makes it 70% full. What is the tank's full capacity in litres? End with 'Answer: <number>'.", [r"\b300\b"]),
 ("How many ways can 4 students be selected from a group of 9 for a committee? End with 'Answer: <number>'.", [r"\b126\b"]),
 ("A shirt costs 45 euro after a 25% discount. What was the original price in euro? End with 'Answer: <number>'.", [r"\b60\b"]),
 ("A sequence starts 4, 9, 14, 19, and continues with the same common difference. What is the 50th term? End with 'Answer: <number>'.", [r"\b249\b"]),
 ("Three friends split a bill of 87 euro so that Anna pays twice as much as Ben, and Carl pays 9 euro less than Ben. How much does Ben pay in euro? End with 'Answer: <number>'.", [r"\b24\b"]),
 ("A cube has a surface area of 384 cm^2. What is its volume in cm^3? End with 'Answer: <number>'.", [r"\b512\b"]),
 ("A cyclist rides uphill at 12 km/h for 36 minutes, then downhill at 24 km/h for 18 minutes. What total distance in km did she cover? End with 'Answer: <number>'.", [r"\b14(?:\.4|,4)\b"]),
 ("If today is Wednesday, what day of the week will it be in 100 days? End with 'Answer: <weekday>'.", [r"\bfriday\b"]),
 ("A password has 4 characters: 2 different letters (A-Z) followed by 2 digits (0-9, repetition allowed). How many passwords are possible? End with 'Answer: <number>'.", [r"\b65,?000\b"]),
 ("A company's profit rose from 1.25 million euro to 1.6 million euro. What was the percentage increase? End with 'Answer: <number> %' to one decimal place.", [r"\b28(?:\.0)?\s*%"]),
 ("What is the smallest positive integer that is divisible by both 8 and 12 and is greater than 50? End with 'Answer: <number>'.", [r"\b72\b"]),
 ("A rope is cut into two pieces in the ratio 5:7. The longer piece is 9 m longer than the shorter piece. How long is the whole rope in metres? End with 'Answer: <number>'.", [r"\b54\b"]),
 ("A clock shows exactly 3:15. What is the smaller angle between the hour hand and the minute hand in degrees? End with 'Answer: <number>'.", [r"\b7(?:\.5|,5)\b"]),
 ("A bag has 6 red, 4 green and 5 blue balls. Two balls are drawn at random without replacement. What is the probability, as a reduced fraction, that both are red? End with 'Answer: <fraction>'.", [r"\b1\s*/\s*7\b"]),
]

def ask(q):
    body = {"model": LANE_MODEL, "messages": [{"role": "user", "content": q}],
            "max_tokens": 8192, "temperature": 0}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
    ch = r["choices"][0]
    return (ch["message"].get("content") or ""), ch["finish_reason"], r["usage"]["completion_tokens"]

t0 = time.time()
with cf.ThreadPoolExecutor(8) as ex:
    res = list(ex.map(ask, [q for q, _ in Q]))
el = time.time() - t0
ok, fails, toks, trunc = 0, [], 0, 0
for (q, pats), (a, fin, ct) in zip(Q, res):
    tail = a[-300:]
    hit = any(re.search(p, tail, re.I) for p in pats)
    ok += hit; toks += ct; trunc += (fin == "length")
    if not hit:
        fails.append((q[:70], fin, repr(a.strip()[-90:])))
print(f"[{label}] hardquiz: {ok}/{len(Q)} correct | {toks} completion tokens | {el:.0f}s | truncated={trunc}")
for f in fails:
    print("   FAIL:", f)
