---
title: "DeepSeek-V4.1-Flash-1214 on Two RTX PRO 6000 with Flare: Third Try, and It Replaces ERNIE 5.5"
date: 2026-12-19T12:40:00+0100
draft: false
description: "A 2.35-bit TrellisMX package of DeepSeek-V4.1-Flash-1214 runs on NVIDIA Flare on my two RTX PRO 6000 Max-Q cards, on the same AM5 box where two earlier tries fell short. It failed to start until I raised an 8 MiB memlock limit. On eight coding tasks with hidden tests it solved 24 of 24 runs in two thirds of ERNIE's time. The 2.65-bit package was slower and showed no gain."
summary: "DeepSeek-V4.1-Flash-1214 scores 41 on the Artificial Analysis index at max effort, against 31 for ERNIE 5.5 Flash. A 2.35-bit TrellisMX package for Flare runs it on two RTX PRO 6000 at 243 to 248 tok/s for one request with thinking on, and prefills 24,000 tok/s. Startup failed with ENOMEM until the user manager's memlock limit went from 8 MiB to unlimited. In OpenCode, on eight coding tasks with hidden tests, it solved 24 of 24 runs in 934 s. ERNIE solved 22 in 1,409 s, and the 2.65-bit package solved 23 in 1,108 s."
tags:
  - llm-inference
  - deepseek
  - deepseek-v4.1-flash
  - flare
  - trellismx
  - engram
  - io-uring
  - memlock
  - agent-benchmark
  - rtx-pro-6000
  - blackwell
  - self-hosting
  - benchmark
images:
  - "/dsv41-1214-benchmarks.png"
categories:
  - engineering
  - infrastructure
keywords:
  - DeepSeek-V4.1-Flash-1214
  - TrellisMX
  - NVIDIA Flare
  - Engram
  - memlock ENOMEM
  - io_uring
  - RTX PRO 6000 Max-Q
  - ERNIE 5.5 Flash
  - OpenCode
---

This morning I published a post about
[ERNIE 5.5 Flash](/posts/ernie-5.5-flash-two-rtx-pro-6000-flare/), the main
model on my two RTX PRO 6000 Max-Q cards since December 11. By lunch it was
no longer the main model.

DeepSeek-V4.1-Flash failed on these cards twice before. In September a 2-bit
EXL3 pack
[decoded at 94 to 104 tok/s](/posts/deepseek-v41-flash-552b-exl3-two-rtx-pro-6000/).
On November 28 a 3-bit pack reached
[106 to 133 tok/s on code](/posts/deepseek-v41-flash-3bpw-engram-on-nvme-removed/),
and I deleted it. GLM-5.3-Flash was faster, and the RAM upgrade I had
considered stayed unbought.

Two things changed since then. DeepSeek released the 1214 checkpoint, which
scores 41 on the Artificial Analysis Intelligence Index at max effort. The
October checkpoint scores 32, and ERNIE scores 31. Then a post on
r/BlackwellPerformance reported a 2.35-bit package for NVIDIA Flare on two
RTX PRO 6000 at 300 W. That setup matched DeepSeek's API on GPQA Diamond
(91.2 against 92.2%) and AIME 2025 (96.7 against 95.0%), and passed 60 of 60
tool calls.

So I tried a third time, on the same AM5 box with the same RAM.

![DeepSeek-V4.1-Flash-1214 on two RTX PRO 6000 Max-Q: the speed test against ERNIE 5.5 Flash, and wall time on eight coding tasks](/dsv41-1214-benchmarks.png)

## Two packages

The model has a 552B backbone and 196B of Engram tables. As in my earlier
tries, the tables stay on disk. local-inference-lab
publishes two TrellisMX packages for Flare, both for two 96 GB SM120 cards:

| Package | Size on disk | Experts | Publisher KL (OOD15) | Top-1 |
|---|---:|---|---:|---:|
| [2.35 bpw, "v4"](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE) | 359 GiB | all in VRAM | 0.0387 | 91.98% |
| [2.65 bpw, "v7"](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-TrellisMX-2.65bpw-FLARE) | 376 GiB | 92% in VRAM, the rest in RAM | 0.0321 | 92.81% |

The sizes leave out the files for a single card. The v7 name confused me at
first. A Reddit comment said "V7 out now", and I looked for a new revision
of the 2.35-bit repository. It is a separate repository, released on
December 18.

The 2.65-bit package does not fit in 192 GB of VRAM. Flare runs it in pool
mode: 152 GiB of experts on the cards and 24 GiB in host RAM. The publisher
ran SWE-bench Verified on 100 tasks with it and got 71, against 72 for the
unquantized model. That gap is not significant.

Both packages use the same Flare image, `flare:0.7.5-lil-dcp`, and the same
publisher key as the ERNIE package.

## ENOMEM before the first token

The first start of the 2.35-bit package stopped with this error:

```
resident Engram load cancelled
```

That message hides the cause. With `--no-embedding-table-resident-scales`
the real error came out:

```
register Engram staging: Cannot allocate memory (os error 12)
```

Flare reads the Engram tables from disk with io_uring, and it registers
staging buffers for that. Registered buffers count as locked memory. My
container already ran with `--ulimit memlock=-1`. A rootless container
cannot get more than its parent has, though, and the parent is the systemd
user manager. On my Fedora system its hard limit was 8 MiB.

To test, I raised the limit of the running user manager with
`prlimit --pid <pid> --memlock=unlimited:unlimited`. That fix does not
survive a reboot. The fix that stays is a drop-in for every user manager:

```ini
# /etc/systemd/system/user@.service.d/90-memlock.conf
[Service]
LimitMEMLOCK=infinity
```

The service unit for the model also sets `LimitMEMLOCK=infinity`. The
package README asks for `--security-opt seccomp=unconfined`, because podman's
default seccomp profile blocks io_uring.

The 8 MiB limit does not show up anywhere until something needs locked
memory. ERNIE has no Engram tables, so it never hit the limit.

## Speed

Same scripts as for ERNIE this morning, on the same cards at 325 W. First,
256 output tokens with thinking on, two runs:

| Requests at once | ERNIE 5.5 Flash | DeepSeek 2.35 bpw | DeepSeek 2.65 bpw |
|---|---:|---:|---:|
| 1 | 179 to 201 tok/s | 243 to 248 tok/s | 204 to 222 tok/s |
| 2 | 303 to 306 tok/s | 346 to 361 tok/s | 289 to 318 tok/s |
| 4 | 471 to 473 tok/s | 458 to 480 tok/s | 422 to 447 tok/s |
| 8 | 701 to 725 tok/s | 653 to 654 tok/s | 552 to 553 tok/s |

DeepSeek is faster with one or two requests. ERNIE is faster with eight.

Then 700-token answers with thinking off, total tok/s, one run:

| Requests at once | ERNIE code | DeepSeek 2.35 code | ERNIE prose | DeepSeek 2.35 prose |
|---|---:|---:|---:|---:|
| 1 | 339 | 317 | 165 | 202 |
| 4 | 599 | 702 | 415 | 430 |
| 8 | 914 | 1,037 | 564 | 592 |
| 16 | 1,180 | 1,291 | 743 | 852 |

The biggest difference is prefill. On a 43,625-token prompt, the 2.35-bit
package returned the first token after 1.8 s, which is about 24,100 tok/s.
ERNIE did about 10,900, and the 2.65-bit package about 14,800. A coding
agent sends its whole context again on every turn, so prefill counts there.

A prompt of 115,042 tokens asked for the last line number in a long list.
The 2.35-bit package answered correctly after 5 s, and the 2.65-bit package
after 8 s. Four short questions with exact answers passed 4 of 4 in two runs
on both packages. A forced tool call to the 2.35-bit package came back
correct.

The 2.65-bit package drew about 300 W per card instead of 325. Probably the
cards wait for the experts that live in host RAM.

## Eight coding tasks

Speed alone does not tell me which model to give my agents. I wrote eight
small repositories, each with a task and a set of hidden tests that the
model never sees:

- a bug fix from an issue: exact money, UTC months, the sign of refunds
- a token bucket in Rust, from a spec with rounding and overflow cases
- a rename across a small package, with a deprecated wrapper
- a log rotation bug, found from an incident log
- a shell script that turns `nvidia-smi` CSV into typed JSON
- an asyncio fetcher with a shared limit, retries and timeouts
- the next run time of a cron expression, with the classic day-of-month or
  day-of-week rule
- RFC 6902 JSON Patch, atomic, with RFC 6901 escaping

Before any model ran, I checked every hidden test set against a solution of
my own. OpenCode ran each task three times per model, headless, with effort
`high`, no MCP servers and no global instructions. Three runs went at the
same time.

| Model | Hidden tests | Runs solved | Wall time, all runs |
|---|---:|---:|---:|
| ERNIE 5.5 Flash | 443/450 | 22/24 | 1,409 s |
| DeepSeek 2.35 bpw | 450/450 | 24/24 | 934 s |
| DeepSeek 2.65 bpw | 449/450 | 23/24 | 1,108 s |

ERNIE failed one log rotation run badly (3 of 9 tests) and missed one test
in one rename run. The 2.65-bit package missed the same rename test once.

These tasks were too easy to rank the models by quality. All three are
near the ceiling, and two failed runs out of 24 is not a significant
difference. Time is the clear result. The 2.35-bit package did the same
work in two thirds of ERNIE's time, and it was the fastest on five of the
eight tasks.

## Why not the 2.65-bit package

On paper the 2.65-bit package is closer to the original model. But the gap
is small: a KL divergence of 0.032 against 0.039, and 92.8 against 92.0%
top-1 agreement. Even if that gap were worth two points of solved tasks,
70 against 72%, I would need thousands of tasks to see it. I can run
dozens.

The cost of the 2.65-bit package shows on every request, though. It is 10
to 40% slower than the 2.35-bit package and uses about 9 GiB more host RAM.
I keep it on disk in case a new revision changes the picture.

## The request option that fails

My old test scripts sent `chat_template_kwargs: {"thinking": true}`. Flare's
DeepSeek template rejects that with HTTP 400:

```
unsupported DeepSeek prompt option: thinking
```

These shapes work:

- top-level `reasoning_effort`: `low`, `medium`, `high`, `xhigh` or `max`
- `chat_template_kwargs: {"enable_thinking": false}` to turn thinking off
- `chat_template_kwargs: {"reasoning_effort": 75}`

On a trivial question, efforts `low` to `xhigh` all produced the same 40
characters of reasoning, and `max` produced 58. A request with no effort
also produced 40. My clients send `high`.

## What runs on the machine now

- DeepSeek-V4.1-Flash-1214, the 2.35-bit package, starts at boot
- Flare `0.7.5-lil-dcp`, tensor parallel 2, up to 16 requests
- MTP with up to 7 draft tokens, adaptive verification
- Engram tables on disk, 32G table cache, 12G prefix cache
- `--bypass-performance-check`, for the same PCIe reason as ERNIE
- memlock unlimited, seccomp unconfined
- the machine uses about 65 GiB of RAM with the model loaded

ERNIE stays installed, and I can start it by hand. The two cannot run at the
same time. omp, OpenCode and the qwen CLI now default to DeepSeek at effort
`high`.

## Limits

The quality claim rests on the index, which comes from vendor APIs, and on
the Reddit comparison with DeepSeek's API. My own tasks show that DeepSeek
is faster and at least as good as ERNIE on work of this size. They do not
show that it is better.

The tasks are small, and three runs per task is little. The speed tests
ran once or twice each. All runs are from one day and one machine.

The Flare image and the package come from a third party, not from DeepSeek
or NVIDIA. A new revision can change the speed or the output.

The measurements, the speed scripts and the agent bench with all eight
tasks and their hidden tests are in
[static/benchmarks/dsv41-1214-flare-20261219](https://github.com/stondo/stondo.github.io/tree/main/static/benchmarks/dsv41-1214-flare-20261219).
