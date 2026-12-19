# DeepSeek-V4.1-Flash-1214 on two RTX PRO 6000 Max-Q, 2026-12-19

Data for the post
[DeepSeek-V4.1-Flash-1214 on Two RTX PRO 6000 with Flare](https://stondo.github.io/posts/deepseek-v4.1-flash-1214-two-rtx-pro-6000-flare/).

- `measurements.json`: every number in the post, with the method of each test.
- `speed.py`: 256-token speed test, 1 to 8 requests at once.
  Run `LANE_MODEL=DeepSeek-V4.1-Flash python3 speed.py speed PORT`.
- `concurrency.py`: 700-token answers with thinking off, 1 to 16 requests at once.
  Run `python3 concurrency.py http://127.0.0.1:PORT DeepSeek-V4.1-Flash`.
- `smoke.py`: four exact answers with thinking on, decode with thinking off, and a
  43,625-token prefill. Run `python3 smoke.py http://127.0.0.1:PORT DeepSeek-V4.1-Flash`.
- `effort_probe.py`: which reasoning options the server accepts.
  Run `python3 effort_probe.py http://127.0.0.1:PORT DeepSeek-V4.1-Flash`.
- `agentbench/`: the eight coding tasks, their hidden tests, the runner and the per-run
  results. See `agentbench/README.md`.

The figures come from `scripts/dsv41_1214_figures.py` in this repository.
