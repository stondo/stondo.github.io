---
title: "Muse Glimmer 1.5 on One RTX 5090 with Basalt: A 30B Dense Model Replaces Qwen4, and Two of My Fixes Are in the Release"
date: 2026-12-25T13:40:00+0100
draft: false
description: "Meta's Muse Glimmer 1.5 30B replaced Qwen4-35B-A3B on my RTX 5090. The whole model fits on the card with a 1M-token int8 KV cache. On eight coding tasks it took two thirds of Qwen4's time and a third of its tokens. On a CommonMark renderer built from the spec it passed 652 of 652 in three of four runs. Two bugs stood in the way, and my fixes for both are in Basalt 0.11.0."
summary: "Muse Glimmer 1.5 30B scores 31 on the Artificial Analysis index, against 24 for Qwen4-35B-A3B. On one RTX 5090 with Basalt it needs 17.9 GiB for weights and 7.1 GiB for a 1M-token int8 KV cache. On eight coding tasks in OpenCode it solved 21 of 24 runs in 1,204 s, against 24 of 24 in 1,820 s for Qwen4, and missed the same hidden test three times. On a CommonMark task with 652 examples it scored 652, 651, 652 and 652 in 466 to 729 s per run. Qwen4 ran out of the 45-minute limit twice. A reply parser bug and a VRAM bug blocked it at first. I sent fixes for both, and Basalt 0.11.0 ships them."
tags:
  - llm-inference
  - muse-glimmer
  - meta
  - qwen4
  - basalt
  - nvfp4
  - agent-benchmark
  - commonmark
  - rtx-5090
  - blackwell
  - open-source
  - self-hosting
  - benchmark
images:
  - "/glimmer-benchmarks.png"
categories:
  - engineering
  - infrastructure
keywords:
  - Muse Glimmer 1.5
  - Basalt
  - Qwen4-35B-A3B
  - NVFP4
  - RTX 5090
  - OpenCode
  - CommonMark
  - agent benchmark
---

Since December 4 my RTX 5090 ran
[Qwen4-35B-A3B on Basalt](/posts/qwen4-35b-a3b-basalt-rtx5090-vs-inkling-2-mini/),
and since December 12 with
[8-bit experts](/posts/qwen4-35b-a3b-mxfp8-quality-rtx5090/). On December 21
I replaced it with Meta's Muse Glimmer 1.5 30B.

Glimmer is a dense model with 30B parameters, 52 layers, vision and a DFlash 2
drafter. It scores 31 on the Artificial Analysis Intelligence Index (v5.1).
Qwen4-35B-A3B scores 24. A dense 30B model in NVFP4 fits on a 32 GB card, so
no part of it runs from RAM. The 8-bit Qwen4 pack kept about a quarter of its
experts in RAM.

![Muse Glimmer 1.5 30B against Qwen4-35B-A3B on one RTX 5090: wall time on eight coding tasks, and the CommonMark task per run](/glimmer-benchmarks.png)

## The pack

Basalt publishes one file,
[Muse-Glimmer-1.5-30B-NVFP4.basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt),
17.98 GiB. It repacks Meta's own NVFP4 release without rounding anything
again. The vision tower and the drafter are in the same file.

The pack card measures it against the BF16 model on Basalt's quality suite
of 417 conversations. With an int8 KV cache it reports a KL divergence of
0.049 and 93.1% top-1 agreement. That distance is Meta's NVFP4 rounding. I did not repeat that
measurement on my card.

With the desktop on the same card, `--gpu-plan` reported 17.9 GiB for weights
and workspace and 7.1 GiB for an int8 KV cache of 1,048,576 tokens. That
leaves room, out of 30.1 GiB free.

## Two bugs before the switch

Glimmer arrived in Basalt 0.10.0. Two bugs kept me from making it the default.

The first bug lost reasoning. Glimmer frames its replies with special tokens
such as `<|message|>` and `<|eom|>`. Basalt's reply parser found them by their
text. When the model wrote such a marker inside its reasoning, often while it
thought about the reply format, the parser ended the message there. The rest
of the reasoning went to the answer, or got lost. Another user reported it as
[issue #3590](https://github.com/jesdga95/basalt/issues/3590).

The tokenizer already keeps the two cases apart. A framing marker is one
special token, and the same characters written as text are four or five
ordinary tokens. My fix,
[PR #3610](https://github.com/jesdga95/basalt/pull/3610), makes the parser
read the four framing tokens by their id. A quoted marker now stays text. The
maintainer merged it on December 20.

The second bug stopped a start with vision. `--gpu-plan` read the free VRAM
before the image encoder loaded. The real start loaded the encoder first,
read the free VRAM after that, and still charged the full reserve on top. So a
context that the dry run approved could fail at start.
[Issue #3766](https://github.com/jesdga95/basalt/issues/3766) measured the gap
at about 356 MiB.

I reproduced the second bug with the release pack.
[PR #3810](https://github.com/jesdga95/basalt/pull/3810) takes what the
encoder leaves on the card out of the card's spare, with a cap at half the
reserve. Then the start sizes the context the same way the dry run does. The
maintainer merged it on December 21.

Until a release had both fixes, I ran source builds of Basalt's main branch.
Basalt 0.11.0 came out on December 23 with both. I moved the service to the
release on December 24.

## Eight coding tasks

These are the same eight tasks as in my
[DeepSeek post](/posts/deepseek-v4.1-flash-1214-two-rtx-pro-6000-flare/):
small repositories, each with a task and hidden tests that the model never
sees. OpenCode ran each task three times per model, headless, with effort
`high`. On this card both models served one request at a time, with an int8
KV cache and a 1M context.

| Model | Hidden tests | Runs solved | Wall time, all runs | Median run | Tokens per run, median |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B, MXFP8 | 450/450 | 24/24 | 1,820 s | 55 s | 23,005 |
| Muse Glimmer 1.5 30B | 447/450 | 21/24 | 1,204 s | 35 s | 7,238 |

The token column counts output and reasoning together.

Glimmer missed one hidden test, the same one in all three runs of the rename
task. It renamed the function and kept a deprecated wrapper, but it did not
export the old name from the package's `__init__`. An old import of the form
`from shop import old_name` then fails. ERNIE 5.5 and one DeepSeek package
missed the same test once each.

Qwen4 solved everything. Glimmer finished the same work in two thirds of the
time, with a third of the tokens. Most of the gap is reasoning: Qwen4 thinks
much longer per step.

## A harder task: CommonMark from the spec

All my recent models score near the top of the eight tasks. So I added a
ninth one. The model gets the CommonMark 0.31.2 spec, a third of its examples
as visible tests, and an empty `cmark.py`. It must write a parser and HTML
renderer with the standard library only. A hidden scorer runs all 652
examples of the spec, each with a 2 s limit and an 8 GiB memory cap. Each run
has 45 minutes.

| Model | Passed of 652, per clean run | Time per run | Reasoning tokens per run |
|---|---|---|---|
| Qwen4-35B-A3B | 633, 652, 639 | 2,296 s, two runs hit 2,700 s | 708K to 847K |
| Muse Glimmer 1.5 30B | 652, 651, 652, 652 | 466 to 729 s | 44K to 60K |
| DeepSeek-V4.1-Flash-1214, two RTX PRO 6000 | 652, 652, 652, 652 | 576 to 792 s | 82K to 115K |

Qwen4 reasoned more than ten times longer than Glimmer. It ran out of time in
two of three runs, while its parser still failed some examples. Glimmer did
the job in about ten minutes per run on one card. That is close to DeepSeek on
two much larger cards. The DeepSeek runs went two at a time, though, so its
times include sharing the cards.

An outside SIGTERM killed one Glimmer run at 460 s and one run each of Qwen4
and ERNIE. I left those runs out and ran one more Glimmer run instead. I have
not found the source of the signal yet. It stops the OpenCode process, and
the model server keeps running.

## Checks on the release

After the move to Basalt 0.11.0 I checked these cases through the API:

- text with the reasoning in `reasoning_content`
- a tool call, plain and streamed, with finish reason `tool_calls`
- a 64x64 green PNG, answered "Green"
- an OpenCode session that called its Read tool

The service used about 19.1 GB of VRAM with the model loaded.

## What runs on the card now

- Muse Glimmer 1.5 30B, the Basalt NVFP4 pack, on the Basalt 0.11.0 release
- one request at a time, 1,048,576-token context, int8 KV cache
- vision on demand, 3072 MiB VRAM reserve for the desktop
- the release's sampling: temperature 1.0, top_p 0.95, top_k 64, min_p 0
- reasoning effort `low`, `medium`, `high` or `xhigh`. There is no mode with
  thinking off.

OpenCode, omp, pi and the qwen CLI use Glimmer for the local lane. Qwen4 stays
installed, and I can start it by hand on the same release.

## Limits

I did not run a speed suite this time. The agent wall times and token counts
are my only speed data. The quality numbers against BF16 come from the pack
card, not from my card.

Three runs per task, and three or four on CommonMark, are little. The tasks
are mine, and Glimmer's one miss is a single test that it failed every time.
The index comes from vendor APIs. All runs are from one machine.

The measurements, the runner, the CommonMark task with its hidden scorer and
the per-run records are in
[static/benchmarks/glimmer-basalt-20261221](https://github.com/stondo/stondo.github.io/tree/main/static/benchmarks/glimmer-basalt-20261221).
