# ERNIE 5.5 Flash on two RTX PRO 6000 Max-Q, 2026-12-19

Data for the post
[ERNIE 5.5 Flash on Two RTX PRO 6000 with Flare](https://stondo.github.io/posts/ernie-5.5-flash-two-rtx-pro-6000-flare/).

- `measurements.json`: every number in the post, with the method of each test.
- `speed.py`: the speed script used for GLM-5.3-Flash on 2026-11-28 and for ERNIE here.
  Run `LANE_MODEL=ERNIE-5.5-Flash-Preview python3 speed.py speed PORT`.
- `concurrency.py`: 700-token answers with thinking off, 1 to 16 requests at once.
  Run `python3 concurrency.py http://127.0.0.1:PORT ERNIE-5.5-Flash-Preview`.
- `smoke.py`: four exact answers with thinking on, decode with thinking off, and a
  43,640-token prefill. Run `python3 smoke.py http://127.0.0.1:PORT ERNIE-5.5-Flash-Preview`.

The figures come from `scripts/ernie55_figures.py` in this repository.
