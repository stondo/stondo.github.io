---
title: "Qwen4-35B-A3B on One RTX 5090: 8-Bit Experts Halve the Error Against BF16, and My Old Pack Was the Worst of Three"
date: 2026-12-12T11:02:12+0100
draft: false
description: "Three Qwen4-35B-A3B packs measured against the BF16 model on one RTX 5090 with Basalt's public quality suite: MXFP8, the published NVFP4 pack and the RadixArk NVFP4 pack I ran until today. Then speed, a 512K and a 1M-token context, int8 KV, and why I stopped at MXFP8."
summary: "Eight days ago I picked RadixArk's NVFP4 checkpoint because a small test put it closest to BF16. Basalt has since shipped Qwen4 in a release, with published packs and a public BF16 reference. On 417 conversations the MXFP8 pack had about half the KL divergence of either NVFP4 pack, and my old pack scored worst. MXFP8 decodes 20 to 35% slower and still runs at 300 to 660 tok/s. It also found a needle at 1,040,387 tokens. It is my default now."
tags:
  - llm-inference
  - qwen
  - qwen4
  - basalt
  - mxfp8
  - nvfp4
  - quantization
  - kl-divergence
  - long-context
  - rtx-5090
  - blackwell
  - self-hosting
  - benchmark
images:
  - "/qwen4-mxfp8-benchmarks.png"
categories:
  - engineering
  - infrastructure
keywords:
  - Qwen4-35B-A3B
  - Basalt
  - MXFP8
  - NVFP4
  - RadixArk
  - KL divergence
  - RTX 5090
  - 1M context
  - int8 KV cache
---

In my [last post](/posts/qwen4-35b-a3b-basalt-rtx5090-vs-inkling-2-mini/) I
moved my local model to Qwen4-35B-A3B on one RTX 5090. I chose RadixArk's
NVFP4 checkpoint because a test of 28 conversations put it a little closer to
the BF16 model than Qwen's own weights.

That was eight days ago. Since then Basalt added Qwen4 to its releases
(0.7.0 to 0.7.3). It also published two ready packs, NVFP4 and MXFP8, and the
BF16 reference that its quality suite scores against. So I could measure all
my options on my own card, against the same reference.

The short version: the 8-bit pack has about half the error of either 4-bit
pack. The pack I ran until today scored worst of the three.

![Qwen4-35B-A3B on one RTX 5090: KL divergence, top-1 agreement and decode speed for three packs](/qwen4-mxfp8-benchmarks.png)

## What I read first

Before I changed anything I looked for numbers from other people. I wanted to
know if any Qwen4 quant beat what I had.

- Unsloth, bartowski, ProCreations and Basalt all published KL divergence
  for their quants. Each used its own text and its own reference, so the
  numbers do not compare across sources.
- Inside each source the pattern was the same. Going from 4-bit to 8-bit
  experts cut KL divergence by about 45 to 55% and added 1.5 to 2.5 points of
  top-1 agreement.
- Users call this model sensitive to quantization. One MLX user ran 16 long
  jobs. The 8-bit build succeeded on 91% of them and the 4-bit build on 81%.
  The 4-bit build also used 2.3 times more tokens.
- antirez's DwarfStar ships a Q4_K build with BF16 dense layers. Its experts
  are 4-bit too, and its published KL divergence comes from only 45 token
  positions. I did not pursue it.

So the question was not which 4-bit file to pick. It was if 8-bit
experts fit on a 32 GB card at a speed I could live with.

## The quality test

Basalt's quality suite v2 has 417 conversations: chat, multilingual, code,
reasoning, tools and long ones. A vLLM pass over the BF16 model stored the top
log-probabilities at every assistant position. `basalt-bench` reads each
conversation through the engine's own decode path and compares. The reference
is public ([jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2)),
so anyone with the card can repeat this.

I ran it on three packs. All three used Basalt 0.7.3, an int8 KV cache and the
same 36,864-token limit:

| Pack | KL divergence, mean | p99 | Top-1 agreement | Perplexity ratio |
|---|---:|---:|---:|---:|
| MXFP8 experts, Q8_0 dense (published) | **0.0390 ± 0.0020** | **0.652** | **95.36%** | **1.012** |
| NVFP4 experts (published) | 0.0712 ± 0.0036 | 1.180 | 93.67% | 1.047 |
| RadixArk NVFP4, converted (my pack until today) | 0.0769 ± 0.0038 | 1.257 | 93.29% | 1.053 |

The error bars come from a bootstrap over conversations. My MXFP8 and NVFP4
numbers match the ones Basalt publishes for the same packs to the third
decimal.

The RadixArk result surprised me. In my last post its pack scored 0.0196
against 0.0230 for a pack rounded from BF16. That test had 28 conversations,
and the two error bars overlapped. On 417 conversations the published NVFP4
pack beats it. I picked it on a difference that was mostly noise.

## Speed

MXFP8 does not fit on the card. About 74% of its experts sit in VRAM and the
rest run from page-locked RAM. The engine swaps them as a conversation needs
them. I ran my usual tests on both published packs, with a 512K context and an
int8 cache:

| Test | MXFP8 | NVFP4 |
|---|---:|---:|
| Decode: conversation / prose / JSON (tok/s) | 444 / 344 / 664 | 549 / 418 / 946 |
| Decode on a short prompt | 362 tok/s | 444 tok/s |
| 104K-token prompt: read, then decode | 4.8 s, then 301 tok/s | 3.5 s, then 457 tok/s |
| GSM8K, first 200 | 196/200 | 197/200 |
| Hard quiz, tools, agent loop, chat, images | all pass | all pass |
| Loaded | 25.3 GiB VRAM, 8.5 GiB RAM | 19.1 GiB VRAM |

MXFP8 costs 19 to 34% of decode speed, depending on the test. It still
generates 300 to 660 tokens a second on one card.

GSM8K and the quiz did not separate the two packs. Both missed the same quiz
question. A KL divergence that is twice as high does not show up on a small
task set. It shows up in how often the top token differs from BF16: at about one
more position in 60 for NVFP4. On long agent runs those choices add up.

## Context: 512K and 1M

Qwen4 has a native context of 1,048,576 tokens. The model needs no rope scaling,
so a higher limit does not change the output for prompts that already fit.

Only 10 of the 40 layers keep a KV cache. At int8 a full million tokens takes
about 12 GiB. Basalt measures int8 within the error bars of fp16, and Qwen
trained this model for a 4-bit KV cache. I saw no reason to keep fp16.

I hid a code in filler text and asked the model for it:

| Prompt | Depth | MXFP8 | NVFP4 |
|---|---|---|---|
| 251,809 tokens | 50% | pass, 13 s | pass, 9 s |
| 514,676 tokens | 25%, 50%, 75% | pass, about 30 s each | pass, about 23 s each |
| 1,040,387 tokens | 50% | pass, 71 s | not run |

The cache grows with each conversation. While the million-token request ran,
it borrowed about 12 GiB from the expert cache. Short requests run at the same
speed with a 1M limit as with 512K (360 against 362 tok/s).

A needle test is easy. It does not show that the model reasons well over a
million tokens. Other users report misses in the middle of very long prompts,
so I treat the 1M limit as room for a large input, not as a promise.

## What I did not test

Basalt's own table puts Unsloth's UD-Q8_K_XL at a KL divergence of 0.033, run
in llama.cpp, and a Q8_0 Basalt pack at 0.0345. That is a little better than
MXFP8's 0.039, by about two standard errors.

I stopped at MXFP8. The full step from 4-bit to 8-bit did not change a single
task result here, so a step about five times smaller will not either. A Q8_0 pack is
also a little larger, so more experts would run from RAM. The 0.033 result
would also mean leaving Basalt for llama.cpp. True BF16 needs about 68 GiB
without the n-gram table, which this card cannot hold.

## What I run now

- Basalt 0.7.3 (the release, not a source build)
- the published MXFP8 pack
- a context limit of 1,048,576 tokens
- an int8 KV cache
- the DFlash 2 drafter, which 0.7.0 made the default on one card

I kept the published NVFP4 pack as a faster fallback and deleted the RadixArk
pack.

These are local measurements on one card, with one run per speed test. The
quality numbers come from text that the engine reads, not from text the model
writes itself.

The measurements, the three quality results and the figure script are in
[static/benchmarks/qwen4-mxfp8-20261212](https://github.com/stondo/stondo.github.io/tree/main/static/benchmarks/qwen4-mxfp8-20261212).
