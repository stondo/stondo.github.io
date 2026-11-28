---
title: "DeepSeek-V4.1-Flash at 3-Bit on Two RTX PRO 6000: The Tables on NVMe Were Never the Problem"
date: 2026-11-28T20:20:00+0100
draft: false
description: "The 3-bit two-card build of DeepSeek-V4.1-Flash needs about 260 GiB of host RAM as published. I ran it with its 111 GB of memory tables on NVMe, built a CUDA-graph-safe read for them, and found that the tables cost nothing measurable in decode. Most of the gap to the published speed was the prompt. I removed the model at the end of the day."
summary: "One day with the diffbot 3-bit pack of DeepSeek-V4.1-Flash on two RTX PRO 6000 cards: a disk reader for its int4 Engram tables, a graph-safe read with a host thread and two kernels, and three starts that all decoded at the same speed. With the reader reading nothing at all, decode stayed at 67 to 88 tok/s. On a code prompt with thinking off the model reached 106 to 133 tok/s, against 157 to 210 published. GLM-5.3-Flash stays, and the 2,200 CHF RAM upgrade stays unbought."
tags:
  - llm-inference
  - deepseek
  - deepseek-v4.1-flash
  - engram
  - exl3
  - vllm
  - cuda
  - cuda-graphs
  - nvme
  - rtx-pro-6000
  - self-hosting
  - benchmark
images:
  - "/v41-3bpw-card.png"
categories:
  - engineering
  - infrastructure
keywords:
  - DeepSeek-V4.1-Flash
  - Engram
  - NVMe
  - CUDA graphs
  - pinned memory
  - vLLM
  - EXL3 3bpw
  - RTX PRO 6000
  - speculative decoding
  - reasoning effort
---

In September I wrote three posts about DeepSeek-V4.1-Flash on my two RTX
PRO 6000 cards. That was the 2-bit build. Its memory tables stayed on NVMe,
it ran without CUDA graphs, and it decoded at about 94 tok/s. I no longer run
that build.

On November 28 I tried the other one. The
[3-bit pack from diffbot](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000)
is the build its author measures against 260 GiB of host RAM. My machine has
far less, and 128 GB more would have cost 2,200 CHF. So I took the cheaper
route first: the 3-bit pack with its tables on NVMe, as in September.

My question was narrow. Does the 3-bit build run that way, and what does it
cost? By the evening I had an answer for each part. Then I deleted
the model.

## The pack and what it wanted

As published, the pack pins three things in host RAM: 5,296 cold experts at
about 70 GiB, its Engram memory tables at 111 GB, and the embedding table at
0.6 GiB. It reports about 230 GiB in use.

The tables are the part that does not fit. A decode step reads a few dozen
rows from them. So the plan was to keep the experts in RAM and read each
step's rows from disk.

The pack has a disk mode, but it does not connect it to vLLM. The reader it
copies into the image handles fp8 tables. This pack stores its tables as
int4: one nibble per value, the low nibble first, and an fp16 scale for each
32 values. I wrote a reader for that format and connected it to vLLM with
four small edits. The pack's own build and serve scripts ran unchanged
through a small docker-to-pod shim.

A test with a synthetic table showed the reader bit for bit equal to the
reference, after rounding to bf16.

## It runs

| | Measured | Pack as published |
|---|---:|---:|
| Process memory | **73.6 GiB** | about 230 GiB in use |
| VRAM per card | about 90 GB | |
| Ready after start | 4 min 35 s | |
| HumanEval subset, 32 problems | 30 of 32 | |

The two HumanEval misses were budget run-outs at 8,192 tokens. The model was
still reasoning. They were not wrong answers. It read a test image right,
and a forced tool call returned the right function.

So the cheap route works. The next question was speed.

## Speed, and a guess that was wrong

| | No CUDA graphs | Piecewise graphs | Full decode graphs | Pack as published |
|---|---:|---:|---:|---:|
| Decode, 1 stream, 21K prompt | 39 tok/s | 70 to 85 tok/s | 73 to 101 tok/s | 114 to 220 tok/s |
| Decode, 4 streams | 152 tok/s | 167 to 193 tok/s | 188 to 217 tok/s | 216 to 406 tok/s |
| Prefill, 41K tokens | 4,630 tok/s | 4,649 tok/s | 4,650 tok/s | 9,000 to 9,800 tok/s |

With graphs on, it lands in the band that the 2-bit build held in September,
at about 94 tok/s.

I expected the graphs to be the difference. A CPU read cannot run inside a
captured CUDA graph, and the September recipe said so: disk mode requires
eager mode. The known fix is a host thread that fills a pinned buffer while
the GPU waits on a flag inside the graph.

I built it, as a small CUDA extension. A submit kernel writes the row ids of
the step into a pinned slot. A host thread reads the rows from NVMe and
writes them back as bf16. A wait kernel spins until they are there and copies
them into the model's staging tensor. All sequence numbers live in memory,
because kernel arguments are fixed at capture.

A test on the real table showed 1,984 rows identical to the reference reader.
It gave the right rows on 200 of 200 replays of a captured graph. The pack
then ran with its own full decode graphs, captured in 3 s.

Decode did not move.

## The reader is 1 ms of an 11 ms step

The extension logs its own time. On decode it took 0.4 to 0.6 ms per table
per step. There are two tables, and a step takes about 11 ms.

So I ran the pack once more with the reads turned off. The reader answered
empty rows and touched no disk.

| One stream, 21K prompt | tok/s |
|---|---:|
| Full graphs, real reads | 73 to 101 |
| Reader reads nothing | 67 to 88 |

![Terminal-style card with the decode bands of the 3-bit build, with and without table reads, against the published figures](/v41-3bpw-card.png)

The same. The tables on NVMe cost nothing measurable in decode. During
single-stream decode the disks saw about 670 reads and writes per second.

That also answers the RAM question. More RAM would take the tables off the
disk. Decode would stay where it is.

## The published numbers use other prompts

The gap to 114 to 220 tok/s had to come from somewhere else. The pack's speed
document gives the answer. Its decode figures come from code prompts with
thinking off, where its speculative decoder predicts well. My probes used an
essay prompt with thinking on.

| One stream | tok/s | Published |
|---|---:|---:|
| Essay prompt, thinking on | 64 to 86 | |
| Speculative decoding off | 64 | |
| Code prompt, thinking off | **106 to 133** | 157 to 210 |

On the essay prompt the decoder accepted 2 to 2.5 tokens per step, and a step
took 40 to 60 ms. With the decoder off, a plain step took 15.6 ms.

On a comparable prompt the model was 1.3 to 1.8 times slower here than
published. I did not find the cause. Two things I ruled out:

- The CPU governor. `powersave` gave 72 tok/s and `performance` gave 86.5,
  inside the spread of 67 to 101 that every start showed.
- The tables. See above.

Two things I could not test. The torch profiler of this vLLM build crashed
the engine when I stopped it, so I have no kernel list. And the published
host has eight memory channels where mine has two. That last one is a guess.

A third HumanEval run on this model gave 26 of 32, with six budget run-outs
against two on the first two starts. I read all six. The reasoning was
coherent from start to end, with no loops. The model thinks for a long time,
and at temperature 1.0 that sometimes runs past the budget.

## Why I removed it

GLM-5.3-Flash decodes at 175 tok/s for one stream on the same cards, and it
ran out of budget on none of the HumanEval problems. This pack does 106 to
133 tok/s on a code prompt with thinking off, and 64 to 86 with thinking on.
Thinking on is its default.

It weighed 322 GB, and it required an API key, so my router could not use it
as it ran. The RAM upgrade would have raised prefill, where the pack runs at
4,600 tok/s against 9,000 to 9,800 published. I did not buy it.

## What I'd tell past me

- Read how the published numbers were measured. Most of my gap was the
  prompt type, and that was on page one of the pack's own document.
- Measure where the time goes before you explain it. I built a graph-safe
  read for a problem that the graphs did not cause.
- Turn the part you suspect off. One start with the reader reading nothing
  settled in four minutes what three starts had only suggested.

## Limits

The HumanEval subset has 32 problems. Each speed figure is one or two runs
on a few starts, and single-stream decode moved between 67 and 101 tok/s
from run to run. Read the rows as bands.

With the reader reading nothing, the model is not itself. Its speculative
decoder may have accepted a different number of tokens per step.

I did not test a real agent session on the 3-bit build. Eight streams gave
71 tok/s in one run, below four, and I did not examine why.

I deleted the run files with the model. The numbers in this post come from
the notes I kept during the day.

## What runs on the machine now

GLM-5.3-Flash, and nothing else from this family. That story is in
[its own post](/posts/glm-5.3-flash-low-vs-high-effort-two-rtx-pro-6000/).

I am now looking at a platform with more memory channels for this class of
model. I have not decided on it.
