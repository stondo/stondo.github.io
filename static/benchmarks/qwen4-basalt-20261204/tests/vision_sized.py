#!/usr/bin/env python3
"""Robust vision smoke: 64x64 PNG with 4 coloured quadrants (TL red, TR green, BL blue, BR yellow)."""
import os
LANE_HOST = os.environ.get("LANE_HOST", "127.0.0.1")          # another machine: LANE_HOST=its address
LANE_MODEL = os.environ.get("LANE_MODEL", "qwen3.8-flash-next")  # served name of the lane under test
import os, json, sys, time, urllib.request, zlib, struct, base64, concurrent.futures as cf
port = sys.argv[1]
def chunk(t, d):
    c = t + d; return struct.pack('>I', len(d)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
W = H = int(os.environ.get("VSIZE", "64"))
quads = {(0, 0): (255, 0, 0), (1, 0): (0, 255, 0), (0, 1): (0, 0, 255), (1, 1): (255, 255, 0)}
rows = b""
for y in range(H):
    row = b"\x00"
    for x in range(W):
        row += bytes(quads[(x // (W // 2), y // (H // 2))])
    rows += row
png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', W, H, 8, 2, 0, 0, 0))
       + chunk(b'IDAT', zlib.compress(rows, 9)) + chunk(b'IEND', b''))
url = f"http://{LANE_HOST}:{port}/v1/chat/completions"
def ask(think, q):
    body = {"model": LANE_MODEL, "max_tokens": 400, "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                {"type": "text", "text": q}]}],
            "chat_template_kwargs": {"enable_thinking": think}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    return (r["choices"][0]["message"].get("content") or "").strip()
tests = [(False, "This image has four coloured quadrants. Name the colour of each quadrant: top-left, top-right, bottom-left, bottom-right. Be brief."),
         (True,  "This image has four coloured quadrants. Name the colour of each quadrant: top-left, top-right, bottom-left, bottom-right. Be brief."),
         (False, "What is in the exact centre of this image, and what are the four colours? Answer in one sentence."),
         (False, "Describe this image in one short sentence.")]
with cf.ThreadPoolExecutor(4) as ex:
    res = list(ex.map(lambda t: ask(*t), tests))
ok = 0
for (think, q), a in zip(tests, res):
    low = a.lower()
    hit = all(c in low for c in ("red", "green", "blue", "yellow"))
    ok += hit
    print(f"  [thinking={think}] {'PASS' if hit else 'FAIL'}: {a[:170]!r}")
print(f"vision port {port}: {ok}/{len(tests)} mention all four colours")
