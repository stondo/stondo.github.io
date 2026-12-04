# Qwen4-35B-A3B on one RTX 5090 with Basalt: measurements of 2026-12-04

Post: https://stondo.github.io/posts/qwen4-35b-a3b-basalt-rtx5090-vs-inkling-2-mini/

## Setup

- One RTX 5090 32 GB, 96 GB RAM. Power limit 450 W unless a file says 600 W.
- Basalt, one slot, 262,144-token fp16 KV cache, 3072 MiB VRAM reserve, one request at a time.
- Qwen4-35B-A3B: Basalt built from pull request #1263 at commit `5612f23a`, pack converted from
  `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3` with `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21`
  added. MTP drafter unless a file says DFlash 2.
- Inkling 2 Mini: Basalt 0.6.2 release, its default pack, DSpark drafter.

## Files

- `measurements.json`: every number in the post.
- `results/qwen4.txt`, `results/inkling2.txt`: the full suite per model (trial server on port 8091).
- `results/qwen4-extra.txt`, `results/inkling2-extra.txt`: the needle at 240K filler and the 512x512 image test.
- `results/qwen4-dflash2.txt`, `results/ab-think.txt`: the drafter comparison.
- `results/pl450.txt`, `results/pl600.txt`: the power-limit runs on the live service (port 8090).
- `results/pl450-power.csv.gz`, `results/pl600-power.csv.gz`: `nvidia-smi` every 200 ms during those runs
  (timestamp, power draw W, power limit W, SM clock MHz, temperature C).
- `results/gsm8k-*-first-200.json`: per-problem GSM8K results (gold, prediction, tokens, seconds).
- `tests/`: the test scripts and `run-suite.sh`, which starts a server and runs them in order.

## Rerun

    export LANE_HOST=127.0.0.1 LANE_MODEL=<served model name>
    python3 tests/fixturebench.py PORT LABEL
    python3 tests/decodebench.py PORT LABEL 100000 5
    python3 tests/hardquiz.py PORT LABEL
    python3 tests/gsm8k.py PORT LABEL 200 1

`gsm8k.py` downloads the GSM8K test file on first use.

## Limits

Each test ran once. The suite is small and GSM8K is public. The Qwen4 engine is an unmerged pull
request. The two 450 W sets come from two server starts and differ by 0.8 s on the 104K prompt.
