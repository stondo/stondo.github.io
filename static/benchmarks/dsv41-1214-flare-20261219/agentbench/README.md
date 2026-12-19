# Agent bench: real coding tasks through OpenCode

Eight small repositories with a task each. OpenCode runs headless against one model lane, and
hidden tests score the result. The model never sees the hidden tests.

| Task | Kind | Hidden tests |
|---|---|---:|
| t1-ledger | bug fix from an issue (Decimal, UTC months, refund sign) | 15 |
| t2-ratelimit | Rust token bucket from a spec (no fraction loss, rounding, overflow) | 10 |
| t3-refactor | multi-file rename with a deprecated wrapper, keyword-only API | 9 |
| t4-rotate | debug from an incident log (lexicographic sort, overwrite, regex) | 9 |
| t5-gpureport | shell script, nvidia-smi CSV to JSON, header mapping, N/A | 10 |
| t6-fetch | asyncio fetcher: shared semaphore, order, retries, timeouts | 13 |
| t7-cron | next fire time for cron, Vixie day-of-month/day-of-week OR | 38 |
| t8-jsonpatch | RFC 6902 JSON Patch, atomic, RFC 6901 escaping | 46 |

Each hidden test set passes against a reference solution (written for the check, not kept here;
t7 expectations come from `croniter`).

## Run

```
uv venv .venv && uv pip install --python .venv/bin/python pytest   # tasks call python3 -m pytest
DS_URL=http://HOST:PORT/v1 python3 bench.py LANE RUNS [PARALLEL] [TASK ...]   # LANE: ernie55 (ERNIE_URL), dsv41-v4, dsv41-v7 (DS_URL)
```

`bench.py` writes an isolated OpenCode config per lane (no MCP servers, no global AGENTS.md,
subagents on the same model, `reasoningEffort` high), copies each task into a fresh git
workspace under `/tmp/agentbench`, runs `opencode run --standalone --auto`, then copies the
hidden tests in and scores them. Per-run records go to `results/<lane>/`.

## Results (two RTX PRO 6000 Max-Q, 2026-12-19, 3 runs per task, 3 in parallel)

| Lane | Hidden tests | Runs fully solved | Wall time, all runs | Median per run |
|---|---:|---:|---:|---:|
| ERNIE 5.5 Flash | 443/450 | 22/24 | 1409 s | 52 s |
| DeepSeek V4.1 Flash 1214 v4 (2.35bpw) | 450/450 | 24/24 | 934 s | 29 s |
| DeepSeek V4.1 Flash 1214 v7 (2.65bpw) | 449/450 | 23/24 | 1108 s | 38 s |

Misses: ERNIE failed one t4 run badly (3/9) and one t3 run by one test (package-level import of
the deprecated name). v7 missed the same t3 test once. All three lanes are near the ceiling of
these tasks, so the quality difference is not significant. The time difference is: v4 finished
the same work in two thirds of ERNIE's time.
