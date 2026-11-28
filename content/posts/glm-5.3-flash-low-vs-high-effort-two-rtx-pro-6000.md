---
title: "GLM-5.3-Flash on Two RTX PRO 6000 at 175 tok/s: The Default Effort Is `max`, and `high` Leans Past `low` on Hard Problems"
date: 2026-11-28T20:15:00+0100
draft: false
description: "GLM-5.3-Flash is now the main model on my two RTX PRO 6000 cards, at 175 tok/s against 39 for the August build. The stock template maps `medium`, `xhigh` and no effort name to `max`. With that fixed, I ran `low` against `high` nine times and added AIME, GPQA and function calling: a lean of about 5 points toward `high`, short of significance, at 2.8 times the tokens of `low`."
summary: "A new SGLang build takes GLM-5.3-Flash from 39 to 175 tok/s on two RTX PRO 6000 cards and makes it my main model over Qwen3.8-Flash-Next. Its chat template sends most client requests to `max`, so I mounted an override that maps them to `high`. Nine runs show `low` and `high` equal on short coding. On AIME, GPQA and function calling, `high` solved 31 problems that `low` missed and `low` solved 18 that `high` missed (p = 0.085), and `high` costs 2.8 times the tokens. The setting I keep: `high` for the main agent, `low` for easy work, `max` only by name."
tags:
  - llm-inference
  - glm-5.3-flash
  - glm
  - sglang
  - nvfp4
  - reasoning-effort
  - rtx-pro-6000
  - blackwell
  - self-hosting
  - benchmark
  - opencode
images:
  - "/glm53-effort-benchmarks.png"
categories:
  - engineering
  - infrastructure
keywords:
  - GLM-5.3-Flash
  - reasoning effort
  - low vs high
  - SGLang
  - NVFP4
  - RTX PRO 6000
  - chat template
  - AIME
  - GPQA
  - BFCL
---

On November 28 I made GLM-5.3-Flash the main model on my two RTX PRO 6000
cards. It took the place of Qwen3.8-Flash-Next.

The last time I wrote about this model on these cards was
[August](/posts/glm-5.3-flash-two-rtx-pro-6000-from-garbage-to-verified/).
That ended with an EXL3 build that answered at 39 tok/s after a long hunt for
a kernel bug. This build answers at 175 tok/s on a short prompt.

Then I found a trap that had nothing to do with speed. The stock chat
template sends most requests to `max`, the most expensive reasoning effort.
Most coding clients never name an effort, or name one the template does not
know.

My question had two parts. Is this build faster than what ran before? And
which effort should my coding agents ask for?

## What changed since August

The August post ended with an EXL3 build on TR3. It worked, and it was slow.
I switched that lane off on the day I started this one.

The new build is the TP2 profile of
[`ormandj/sglang-glm53-flash-sm120`](https://github.com/ormandj/sglang-glm53-flash-sm120)
v0.6.1, on SGLang under Apache 2.0. The checkpoint is
`ormandj/GLM-5.3-Flash-W4A16-NVFP4-K32-Experts-FP8-WO`. It runs tensor
parallel over both cards, with native MTP drafting and a 524,288-token
context. The download checked the sha256 of every large file, and the
container image is pinned by digest.

I picked GLM-5.3-Flash for a plain reason. By public benchmarks, no model
that fits on two cards at full quality scores clearly above Flash-Next.
GLM-5.3-Flash shares the top of that class with it, at an Intelligence Index
of 28 to 29. DeepSeek-V4.1-Flash-1017 scores higher. Its best two-card build
needs about 260 GiB of host RAM, which this machine does not have. I tried a
third way with that model and wrote about it in
[a follow-up post](/posts/deepseek-v41-flash-3bpw-engram-on-nvme-removed/).

## Speed

The same speed test as always, with 256 output tokens:

| Requests at once | GLM-5.3-Flash | Qwen3.8-Flash-Next NVFP4 |
|---|---:|---:|
| 1 | **175 tok/s** | 162 tok/s |
| 2 | 277 tok/s | **285 tok/s** |
| 4 | 392 tok/s | **499 tok/s** |
| 8 | 399 tok/s | **798 tok/s** |

GLM wins with one request and loses with several. The Flash-Next figures are
from November 23, on the NVFP4 build that ran before.

Eight requests give GLM no more than four. The lane runs four requests at a
time and holds the rest in a queue. Flash-Next takes eight at once.

A second probe, 768 tokens over five runs, gave 180 tok/s for one stream on a
short prompt, with a standard deviation of 2.3. After a 30,437-token prompt
the first token came after 4.4 s. That is 7.0K tok/s of prefill, and decode
ran at 167 tok/s from there.

The author of the build measured 192 tok/s for one stream and 391 tok/s for
four. That machine ran the same cards at a lower power limit.

## The default effort is the most expensive one

The stock template knows three effort names: `low`, `high` and `max`. Any
other name means `max`. So does no name at all.

That matters because of what clients send. Most clients send `medium` or
`xhigh`, or leave the effort out. Without a change, almost every request from
an agent would have run at `max`.

Four small tasks show what that costs. Each had a budget of 4,096 tokens:

| Task | `low` | `high` | `max` |
|---|---:|---:|---|
| Reply with one word | **3 tokens** | 35 tokens | 68 tokens |
| Arithmetic word problem | **25 tokens** | 78 tokens | 120 tokens |
| Is 1,000,003 prime? | **939 tokens** | 3,449 tokens | ran out |
| Merge-intervals function | **522 tokens** | 643 tokens | ran out |

At `max` the coding task ran out of budget four times out of four. A fifth
run finished in 3,712 tokens. I read that reasoning. It had 79 sentences, 78
of them distinct, and the function written out five times. The model was
deliberating. It did not know when to stop.

So the lane mounts a template override. It is the stock file with line 2
changed:

- `low`, `high` and `max` stay as named.
- `medium`, `xhigh`, unknown names and unnamed requests run at `high`.

I compared 14 renders of the override with the stock template, with and
without tools. They differ in the effort line only.

## `low` against `high`, nine runs

With the trap closed, the open question was which of the two an agent should
get. A first pass with three seeds showed no difference, so I ran six more
and added a set of hard problems.

The tests are the ones from my Flash-Next posts. The core suite has 16 cases:
Python code, structured output, tool arguments and small repairs with tools.
Then came a fixed 32-problem subset of HumanEval. Budgets were 16,384 tokens
per core request and 8,192 per HumanEval request. Every request ran with the
publisher's settings: temperature 1.0 and `top_p` 0.95.

| Nine seeds | `low` | `high` |
|---|---:|---:|
| Core cases passed, of 144 case-runs | 136 | **137** |
| HumanEval passed, of 288 case-runs | 269 | **274** |
| Tokens per pass, core cases | **3,367** | 9,350 |
| Seconds per core pass | **18** | 53 |

One case-run separates them on each test. On short coding, `low` and `high`
are equal. `high` costs 2.8 times the tokens and three times the seconds.

Short coding does not push a reasoning model. So I added four harder sets and
ran each once per effort: AIME 2025, AIME 2026, GPQA-Diamond, and five
subsets of a function-calling benchmark (BFCL). The reasoning sets ran at
temperature 1.0 and BFCL at temperature 0.

| Hard set | `low` | `high` |
|---|---:|---:|
| AIME 2025, of 30 | 14 | **17** |
| AIME 2026, of 30 | 19 | **21** |
| GPQA-Diamond, of 197 | 141 | **149** |
| BFCL, five subsets, of 1,240 calls | 83.9 % | **84.2 %** |

Counted problem by problem over the three reasoning sets: `high` solved 31
problems that `low` missed, and `low` solved 18 that `high` missed. That is
a lean of about 5 points toward `high`. The exact p is 0.085, so the lean is
consistent and falls short of significance. On function calls the two are
equal.

![Tokens per core pass, hard sets and decode speed for GLM-5.3-Flash at `low` and `high`, against Qwen3.8-Flash-Next](/glm53-effort-benchmarks.png)

For completeness, `max` on three seeds passed 40 of 48 core case-runs, with 8
run-outs, at 77,129 tokens and 437 s per pass. On HumanEval it passed 78 of
96, with 18 run-outs.

## What runs on the machine now

GLM-5.3-Flash starts at boot and is the model every request gets on these
cards. Flash-Next stays installed for a session by hand. The setting I keep
is `high` for the main agent, `low` for easy work, and `max` only when I name
it.

Four things about this build are worth knowing before you use it:

- It cannot switch thinking off. The template always emits the effort line.
- Temperature 0 is not reproducible. The same request gave different text on
  two runs, at 167 and 166 tokens.
- It leaves about three times more host RAM free than the Flash-Next build,
  which had filled the swap.
- The first start took 7 min 30 s, with kernel compilation. A warm restart
  takes 3 min 7 s.

Vision passed 4 of 4 pictures. A forced tool call returned the right
function and arguments. Six requests at once all completed, and two of them
waited about 1 s.

## Limits

Sixteen local cases and 32 HumanEval problems are a small suite. At
temperature 1.0 every answer is a draw. I have nine per case for `low` and
`high`, which is enough to call them equal on these tests and no more.

The hard sets ran once per effort. The 5-point lean comes from 49
disagreeing problems out of 257. It is a direction, and it needs more runs to
become a result. BFCL ran greedy on a model whose greedy path is not stable.

The speed figures are short-prompt numbers, apart from the one row at 30K
tokens. I did not measure a full agent session, and I did not measure more
than four requests on GLM.

The nine-seed summary and the hard-set runs are in my notes. I have not put
them in a bundle.
